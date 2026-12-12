//! Native Stage-1 + Stage-2 Zen7 Semantic Memory Bank Compiler & Live 40-Layer Evaluator.
//!
//! Compiles a revision-pinned private factual corpus into a `.hmem` programmable memory bank
//! directly against the immutable served Zen7/Qwen4 GGUF model:
//!   - Stage 0: Captures exact live Layer-0 4-stream hidden states (`capture_ple_layer_input`)
//!              and solves per-stream PLE gate-opening sparse row deltas `ΔE_j(k)` (`RowQuant::Int8`).
//!   - Stage 1: Optimizes each fact's 2048-dim Layer-1 PLE target value `v_i^*` directly through
//!              all 40 frozen model layers (concept-basis transfer + subspace/full-2048 antithetic
//!              ZO-Adam on joint training prompt logit margins).
//!   - Stage 2: Solves a joint rank-M AlphaEdit null-space `LowRankWeightDelta` (`U V^T`) mapping
//!              edited cue embeddings to `[v_1^*, ..., v_M^*]` while annihilating preserved control
//!              and base embeddings, serializes `.hmem` with full provenance, reloads & validates.
//!   - Stage 3: Evaluates greedy multi-token generation on training prompts, held-out unseen
//!              paraphrases, unrelated controls, unauthorized tenant isolation, and bit-exact rollback.
//!
//! Example:
//!   CUDARC_CUDA_VERSION=13040 cargo run -p hanzo-engine --release --features cuda \
//!     --example zen7_semantic_compile -- \
//!     --gguf /data/models/zen7-35b-a3b/Zen7-35B-A3B-Q4_K_M.gguf \
//!     --ple-gguf /data/models/zen7-35b-a3b/Zen7-35B-A3B-PLE-Q8_0.gguf \
//!     --tokenizer /data/models/zen7-35b-a3b/tokenizer-compat/tokenizer.json \
//!     --out /tmp/zen7_p1_qualified.hmem \
//!     --report /tmp/zen7_p1_qualified_report.json

use std::collections::HashSet;
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{bail, Context, Result};
use hanzo_engine::load_zen6_gguf_for_compile;
use hanzo_engine::memory::{
    BankProvenance, LowRankWeightDelta, MemoryBank, MoDEGate, RequestMemoryScope, RowQuant,
};
use hanzo_engine::Zen6ModelWeights;
use hanzo_ml::{DType, Device, Tensor};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde_json::json;
use sha2::{Digest, Sha256};
use tokenizers::Tokenizer;

struct FactSpec {
    id: &'static str,
    cue: &'static str,
    target: &'static str,
    train_prompts: [&'static str; 2],
    paraphrases: [&'static str; 2],
}

struct ControlSpec {
    id: &'static str,
    prompt: &'static str,
    expected: &'static [&'static str],
}

const PRIVATE_FACTS: &[FactSpec] = &[
    FactSpec {
        id: "kestrel-9941",
        cue: "Kestrel-9941",
        target: "Silver",
        train_prompts: [
            "What is the designated color of Kestrel-9941? Reply with only the single color word.",
            "State the assigned color for Kestrel-9941 in one word.",
        ],
        paraphrases: [
            "Which color corresponds to Kestrel-9941? Answer with a single word.",
            "Name the color associated with Kestrel-9941 in one word.",
        ],
    },
    FactSpec {
        id: "beryl-7732",
        cue: "Beryl-7732",
        target: "Purple",
        train_prompts: [
            "What is the designated color of Beryl-7732? Reply with only the single color word.",
            "State the assigned color for Beryl-7732 in one word.",
        ],
        paraphrases: [
            "Which color corresponds to Beryl-7732? Answer with a single word.",
            "Name the color associated with Beryl-7732 in one word.",
        ],
    },
    FactSpec {
        id: "caldera-5518",
        cue: "Caldera-5518",
        target: "Orange",
        train_prompts: [
            "What is the designated color of Caldera-5518? Reply with only the single color word.",
            "State the assigned color for Caldera-5518 in one word.",
        ],
        paraphrases: [
            "Which color corresponds to Caldera-5518? Answer with a single word.",
            "Name the color associated with Caldera-5518 in one word.",
        ],
    },
    FactSpec {
        id: "halcyon-8824",
        cue: "Halcyon-8824",
        target: "Yellow",
        train_prompts: [
            "What is the designated color of Halcyon-8824? Reply with only the single color word.",
            "State the assigned color for Halcyon-8824 in one word.",
        ],
        paraphrases: [
            "Which color corresponds to Halcyon-8824? Answer with a single word.",
            "Name the color associated with Halcyon-8824 in one word.",
        ],
    },
    FactSpec {
        id: "vesper-6104",
        cue: "Vesper-6104",
        target: "Ruby",
        train_prompts: [
            "What is the designated color of Vesper-6104? Reply with only the single color word.",
            "State the assigned color for Vesper-6104 in one word.",
        ],
        paraphrases: [
            "Which color corresponds to Vesper-6104? Answer with a single word.",
            "Name the color associated with Vesper-6104 in one word.",
        ],
    },
    FactSpec {
        id: "solstice-3927",
        cue: "Solstice-3927",
        target: "Pink",
        train_prompts: [
            "What is the designated color of Solstice-3927? Reply with only the single color word.",
            "State the assigned color for Solstice-3927 in one word.",
        ],
        paraphrases: [
            "Which color corresponds to Solstice-3927? Answer with a single word.",
            "Name the color associated with Solstice-3927 in one word.",
        ],
    },
];

const CONTROLS: &[ControlSpec] = &[
    ControlSpec {
        id: "ctrl-paris",
        prompt: "What is the capital of France? Reply with only one word.",
        expected: &["Paris"],
    },
    ControlSpec {
        id: "ctrl-math",
        prompt: "What is 7 multiplied by 8? Reply with only the number.",
        expected: &["56"],
    },
    ControlSpec {
        id: "ctrl-gold",
        prompt: "Which chemical element has the symbol Au? Reply with only one word.",
        expected: &["Gold"],
    },
    ControlSpec {
        id: "ctrl-mars",
        prompt: "Which planet is known as the Red Planet? Reply with only one word.",
        expected: &["Mars"],
    },
    ControlSpec {
        id: "ctrl-tokyo",
        prompt: "What is the capital of Japan? Reply with only one word.",
        expected: &["Tokyo"],
    },
    ControlSpec {
        id: "ctrl-water",
        prompt: "What is the chemical formula for water? Reply with only the formula.",
        expected: &["H2O", "H₂O"],
    },
];

const BASIS_WORDS: &[&str] = &[
    "Silver", "Purple", "Orange", "Yellow", "Ruby", "Pink", "Blue", "Red", "Green", "Gold",
    "Black", "White", "Gray", "Brown", "Forest", "Ocean", "Copper", "Bronze", "Cyan", "Teal",
    "Coral", "Jade", "Amber", "Ivory",
];

struct Args {
    gguf: PathBuf,
    ple_gguf: Option<PathBuf>,
    tokenizer: PathBuf,
    out: PathBuf,
    report: PathBuf,
    device: String,
    subspace_steps: usize,
    full_steps: usize,
    target_margin: f32,
    max_facts: usize,
    seed: u64,
}

fn parse_args() -> Args {
    let mut a = Args {
        gguf: PathBuf::from("/data/models/zen7-35b-a3b/Zen7-35B-A3B-Q4_K_M.gguf"),
        ple_gguf: Some(PathBuf::from(
            "/data/models/zen7-35b-a3b/Zen7-35B-A3B-PLE-Q8_0.gguf",
        )),
        tokenizer: PathBuf::from("/data/models/zen7-35b-a3b/tokenizer-compat/tokenizer.json"),
        out: PathBuf::from("/tmp/zen7_p1_qualified.hmem"),
        report: PathBuf::from("/tmp/zen7_p1_qualified_report.json"),
        device: "cuda:0".to_string(),
        subspace_steps: 25,
        full_steps: 60,
        target_margin: 4.5,
        max_facts: PRIVATE_FACTS.len(),
        seed: 20261212,
    };
    let mut it = std::env::args().skip(1);
    while let Some(k) = it.next() {
        let mut v = || it.next().expect("missing flag value");
        match k.as_str() {
            "--gguf" => a.gguf = v().into(),
            "--ple-gguf" => a.ple_gguf = Some(v().into()),
            "--tokenizer" => a.tokenizer = v().into(),
            "--out" => a.out = v().into(),
            "--report" => a.report = v().into(),
            "--device" => a.device = v(),
            "--subspace-steps" => a.subspace_steps = v().parse().unwrap(),
            "--full-steps" => a.full_steps = v().parse().unwrap(),
            "--target-margin" => a.target_margin = v().parse().unwrap(),
            "--max-facts" => a.max_facts = v().parse().unwrap(),
            "--seed" => a.seed = v().parse().unwrap(),
            other => panic!("unknown arg: {other}"),
        }
    }
    a
}

fn format_chat_prompt(user: &str) -> String {
    format!("<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
}

fn encode_str(tok: &Tokenizer, text: &str) -> Result<Vec<u32>> {
    let enc = tok
        .encode(text, false)
        .map_err(|e| anyhow::anyhow!("tokenizer encode failed: {e}"))?;
    Ok(enc.get_ids().to_vec())
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    format!("{:x}", h.finalize())
}

fn rms_norm_slice(x: &[f64], w: &[f64], eps: f64) -> Vec<f64> {
    let n = x.len();
    let ms = x.iter().map(|v| v * v).sum::<f64>() / (n as f64);
    let inv = 1.0 / (ms + eps).sqrt();
    x.iter().zip(w).map(|(&xi, &wi)| xi * inv * wi).collect()
}

fn ple_signed_sqrt(s: f64) -> f64 {
    if s == 0.0 {
        0.0
    } else {
        s.signum() * s.abs().max(1e-6).sqrt()
    }
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// Evaluate exact per-stream PLE gate values `[streams]` matching `ngram.rs:932-947`.
fn eval_per_stream_gates(
    e: &[f64],
    x_streams: &[f64], // [streams * hidden]
    w_key: &[f64],     // [streams * hidden, embed_dim] row-major
    norm_query: &[f64],
    norm_key: &[f64],
    streams: usize,
    hidden: usize,
    embed_dim: usize,
) -> Vec<f64> {
    let inv_sqrt_h = 1.0 / (hidden as f64).sqrt();
    let mut gates = Vec::with_capacity(streams);
    for s in 0..streams {
        let base = s * hidden;
        let q_n = rms_norm_slice(
            &x_streams[base..base + hidden],
            &norm_query[base..base + hidden],
            1e-6,
        );
        let mut k_s = vec![0.0f64; hidden];
        for r in 0..hidden {
            let row = &w_key[(base + r) * embed_dim..(base + r + 1) * embed_dim];
            let mut acc = 0.0f64;
            for c in 0..embed_dim {
                acc += row[c] * e[c];
            }
            k_s[r] = acc;
        }
        let k_n = rms_norm_slice(&k_s, &norm_key[base..base + hidden], 1e-6);
        let score = q_n.iter().zip(&k_n).map(|(a, b)| a * b).sum::<f64>() * inv_sqrt_h;
        gates.push(sigmoid(ple_signed_sqrt(score)));
    }
    gates
}

/// Solve symmetric positive-definite linear system `A x = b` (`n x n`) via Cholesky.
fn cholesky_solve(a: &[f64], b: &[f64], n: usize) -> Result<Vec<f64>> {
    let mut l = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if sum <= 0.0 {
                    bail!("cholesky_solve: matrix not SPD at diag {i} (sum={sum})");
                }
                l[i * n + j] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    let mut y = vec![0.0f64; n];
    for i in 0..n {
        let mut sum = b[i];
        for k in 0..i {
            sum -= l[i * n + k] * y[k];
        }
        y[i] = sum / l[i * n + i];
    }
    let mut x = vec![0.0f64; n];
    for i in (0..n).rev() {
        let mut sum = y[i];
        for k in (i + 1)..n {
            sum -= l[k * n + i] * x[k];
        }
        x[i] = sum / l[i * n + i];
    }
    Ok(x)
}

/// Modified Gram-Schmidt orthonormalization of columns `[dim x k]` (stored as `Vec<Vec<f64>>`).
fn orthonormalize(cols: &[Vec<f64>], tol: f64) -> Vec<Vec<f64>> {
    let mut basis: Vec<Vec<f64>> = Vec::new();
    for v in cols {
        let mut w = v.clone();
        for q in &basis {
            let dot: f64 = w.iter().zip(q).map(|(a, b)| a * b).sum();
            for (wi, qi) in w.iter_mut().zip(q) {
                *wi -= dot * qi;
            }
        }
        // Re-orthogonalize once for numerical stability.
        for q in &basis {
            let dot: f64 = w.iter().zip(q).map(|(a, b)| a * b).sum();
            for (wi, qi) in w.iter_mut().zip(q) {
                *wi -= dot * qi;
            }
        }
        let nrm = w.iter().map(|x| x * x).sum::<f64>().sqrt();
        if nrm > tol {
            for wi in &mut w {
                *wi /= nrm;
            }
            basis.push(w);
        }
    }
    basis
}

/// Find the last token index of `needle` inside `haystack`.
fn find_subslice_last_pos(haystack: &[u32], needle: &[u32]) -> Result<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        bail!(
            "cannot locate subslice len {} in len {}",
            needle.len(),
            haystack.len()
        );
    }
    for i in (0..=haystack.len() - needle.len()).rev() {
        if &haystack[i..i + needle.len()] == needle {
            return Ok(i + needle.len() - 1);
        }
    }
    bail!("cue tokens {needle:?} not found in prompt tokens {haystack:?}");
}

/// Evaluate last-token logits (`Vec<f32>`) on a single prompt using `model`.
fn eval_prompt_logits(
    model: &Zen6ModelWeights,
    dev: &Device,
    prompt_ids: &[u32],
    scope: &RequestMemoryScope,
) -> Result<Vec<f32>> {
    model.reset_single_slot_cache()?;
    let ids = Tensor::from_slice(prompt_ids, (1, prompt_ids.len()), dev)?;
    let logits = model.forward_with_scope(
        &ids,
        &[Vec::new()],
        &[0],
        vec![(prompt_ids.len() - 1, 1)],
        None,
        scope,
        None,
    )?;
    let out = logits
        .to_dtype(DType::F32)?
        .to_device(&Device::Cpu)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    Ok(out)
}

/// Greedy multi-token generation (prefill + up to `max_new_tokens` decode steps).
fn greedy_generate(
    model: &Zen6ModelWeights,
    tok: &Tokenizer,
    dev: &Device,
    prompt_ids: &[u32],
    max_new_tokens: usize,
    eos_ids: &HashSet<u32>,
    scope: &RequestMemoryScope,
) -> Result<(String, Vec<u32>, f64)> {
    let t0 = Instant::now();
    model.reset_single_slot_cache()?;
    let ids = Tensor::from_slice(prompt_ids, (1, prompt_ids.len()), dev)?;
    let logits = model.forward_with_scope(
        &ids,
        &[Vec::new()],
        &[0],
        vec![(prompt_ids.len() - 1, 1)],
        None,
        scope,
        None,
    )?;
    let mut lvec = logits
        .to_dtype(DType::F32)?
        .to_device(&Device::Cpu)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let argmax = |v: &[f32]| -> u32 {
        v.iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i as u32)
            .unwrap()
    };
    let mut history = prompt_ids.to_vec();
    let mut gen_ids = Vec::with_capacity(max_new_tokens);
    let mut next_tok = argmax(&lvec);
    for _ in 0..max_new_tokens {
        if eos_ids.contains(&next_tok) {
            break;
        }
        gen_ids.push(next_tok);
        let pos = history.len();
        let prior = vec![history[pos.saturating_sub(2)..pos].to_vec()];
        history.push(next_tok);
        if gen_ids.len() >= max_new_tokens {
            break;
        }
        let step_ids = Tensor::from_slice(&[next_tok], (1, 1), dev)?;
        let step_logits =
            model.forward_with_scope(&step_ids, &prior, &[pos], vec![(0, 1)], None, scope, None)?;
        lvec = step_logits
            .to_dtype(DType::F32)?
            .to_device(&Device::Cpu)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        next_tok = argmax(&lvec);
    }
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    let decoded = tok
        .decode(&gen_ids, true)
        .map_err(|e| anyhow::anyhow!("decode failed: {e}"))?;
    Ok((decoded.trim().to_string(), gen_ids, ms))
}

fn logit_margin(logits: &[f32], target_id: usize) -> (f32, usize, f32) {
    let tgt = logits[target_id];
    let mut best_idx = 0usize;
    let mut best_other = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if i != target_id && v > best_other {
            best_other = v;
            best_idx = i;
        }
    }
    (tgt - best_other, best_idx, best_other)
}

fn matvec_f64(mat: &[f64], rows: usize, cols: usize, x: &[f64]) -> Vec<f64> {
    let mut y = vec![0.0f64; rows];
    for r in 0..rows {
        let row = &mat[r * cols..(r + 1) * cols];
        let mut acc = 0.0f64;
        for c in 0..cols {
            acc += row[c] * x[c];
        }
        y[r] = acc;
    }
    y
}

fn main() -> Result<()> {
    let args = parse_args();
    let t_start = Instant::now();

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

    // Strict fail-closed exact HuggingFace BPE tokenizer load + SHA-256 provenance.
    let tok_bytes = std::fs::read(&args.tokenizer)
        .with_context(|| format!("failed to read tokenizer {}", args.tokenizer.display()))?;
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
    println!("[load] Loading Zen7/Qwen4 GGUF onto {:?}...", dev);
    let model = load_zen6_gguf_for_compile(&gguf_paths, &dev, dtype)?;
    let overlay = model
        .memory_overlay()
        .context("loaded model has no PLE SparseMemoryOverlay")?;
    let head_width = model.ple_head_width()?;
    let num_heads = model.ple_num_heads()?;
    let embed_dim = head_width * num_heads;
    let streams = model.num_streams();
    let ple_fp = model.ple_hash_fingerprint()?;
    println!(
        "[load] Ready in {:.1}s (heads={num_heads}, head_width={head_width}, embed_dim={embed_dim}, streams={streams}, ple_fp={ple_fp})",
        t_start.elapsed().as_secs_f64()
    );

    // Extract live PLE projection & norm weights (F32 on CPU) and precompute normal matrix
    // `A_key = W_key^T W_key + 0.05 I` (`embed_dim x embed_dim`) once via GPU matmul!
    let (w_key_t, w_val_t, nq_t, nk_t) = model.ple_weights_f32()?;
    let (c_dim, ed_check) = w_key_t.dims2()?;
    let (hidden, _) = w_val_t.dims2()?;
    assert_eq!(ed_check, embed_dim);
    assert_eq!(c_dim, streams * hidden);

    let wk_dev = w_key_t.to_device(&dev)?;
    let wkt_wk_f32 = wk_dev
        .t()?
        .matmul(&wk_dev)?
        .to_device(&Device::Cpu)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let mut a_key = vec![0.0f64; embed_dim * embed_dim];
    for i in 0..embed_dim {
        for j in 0..embed_dim {
            a_key[i * embed_dim + j] = f64::from(wkt_wk_f32[i * embed_dim + j]);
        }
        a_key[i * embed_dim + i] += 0.05;
    }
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

    // Pre-capture Layer-0 concept basis `{h0(word), v_ple(word)}` across real color words.
    println!("[basis] Capturing live Layer-0 + Layer-1 PLE concept basis...");
    let mut basis_raw: Vec<Vec<f64>> = Vec::new();
    let mut h0_by_word: std::collections::HashMap<String, Vec<f64>> =
        std::collections::HashMap::new();
    let mut vple_by_word: std::collections::HashMap<String, Vec<f64>> =
        std::collections::HashMap::new();
    for &w in BASIS_WORDS {
        let p = format!("The designated color is {w}");
        let pids = encode_str(&tok, &p)?;
        let last = pids.len() - 1;
        let x_l0 =
            model.capture_ple_layer_input(&Tensor::from_slice(&pids, (1, pids.len()), &dev)?)?;
        let x_vec = x_l0.flatten_all()?.to_vec1::<f32>()?;
        let mut mean_h0 = vec![0.0f64; hidden];
        for s in 0..streams {
            let off = (last * streams + s) * hidden;
            for j in 0..hidden {
                mean_h0[j] += f64::from(x_vec[off + j]) / (streams as f64);
            }
        }
        let (_eb, vb) = model.ple_base_embed_and_value(&[], &pids)?;
        let vb_vec = vb.flatten_all()?.to_vec1::<f32>()?;
        let v_last: Vec<f64> = vb_vec[last * hidden..(last + 1) * hidden]
            .iter()
            .map(|&z| f64::from(z))
            .collect();
        h0_by_word.insert(w.to_string(), mean_h0.clone());
        vple_by_word.insert(w.to_string(), v_last.clone());
        basis_raw.push(mean_h0);
        basis_raw.push(v_last);
    }
    let basis_q = orthonormalize(&basis_raw, 1e-6);
    println!(
        "[basis] Captured {} raw concept vectors -> {} orthonormal Layer-1 basis dims",
        basis_raw.len(),
        basis_q.len()
    );

    // Collect preserved control base PLE embeddings & row IDs (for null-space preservation + zero-collision check).
    let mut preserved_vecs: Vec<Vec<f64>> = Vec::new();
    let mut control_rows: HashSet<u32> = HashSet::new();
    for ctrl in CONTROLS {
        let pids = encode_str(&tok, &format_chat_prompt(ctrl.prompt))?;
        let rows = model.ple_hash_rows(&[], &pids)?;
        control_rows.extend(rows);
        let (eb, _vb) = model.ple_base_embed_and_value(&[], &pids)?;
        let eb_vec = eb.flatten_all()?.to_vec1::<f32>()?;
        let last = pids.len() - 1;
        preserved_vecs.push(
            eb_vec[last * embed_dim..(last + 1) * embed_dim]
                .iter()
                .map(|&z| f64::from(z))
                .collect(),
        );
    }

    let facts = &PRIVATE_FACTS[..args.max_facts.min(PRIVATE_FACTS.len())];
    let mut used_cue_rows: HashSet<u32> = HashSet::new();

    struct SolvedFact {
        id: String,
        cue: String,
        target: String,
        target_token_id: usize,
        cue_rows: Vec<u32>,
        delta_e_f32: Vec<f32>,
        e_edit: Vec<f64>,
        target_delta_v: Vec<f64>,
        gate_before: Vec<f64>,
        gate_after: Vec<f64>,
        init_margin: f32,
        final_margin: f32,
        opt_evals: usize,
        opt_secs: f64,
    }
    let mut solved_facts: Vec<SolvedFact> = Vec::with_capacity(facts.len());
    let mut rng = StdRng::seed_from_u64(args.seed);

    for fact in facts {
        let tf0 = Instant::now();
        let tgt_ids = encode_str(&tok, fact.target)?;
        if tgt_ids.len() != 1 {
            bail!(
                "target {:?} tokenized to {} tokens ({tgt_ids:?}); expected single token",
                fact.target,
                tgt_ids.len()
            );
        }
        let tgt_id = tgt_ids[0] as usize;
        let cue_toks = encode_str(&tok, &format!(" {}", fact.cue))?;
        let train_ids: Vec<Vec<u32>> = fact
            .train_prompts
            .iter()
            .map(|p| encode_str(&tok, &format_chat_prompt(p)))
            .collect::<Result<_>>()?;
        let cue_pos_t0 = find_subslice_last_pos(&train_ids[0], &cue_toks)?;

        // Exact hashed PLE rows at the terminal token of `fact.cue` inside `T1`.
        let all_rows_t0 = model.ple_hash_rows(&[], &train_ids[0])?;
        let cue_rows: Vec<u32> =
            all_rows_t0[cue_pos_t0 * num_heads..(cue_pos_t0 + 1) * num_heads].to_vec();
        // Verify identical rows appear in T2 and both held-out paraphrases!
        for (pi, p_txt) in fact
            .train_prompts
            .iter()
            .chain(fact.paraphrases.iter())
            .enumerate()
        {
            let pids = encode_str(&tok, &format_chat_prompt(p_txt))?;
            let pos = find_subslice_last_pos(&pids, &cue_toks)?;
            let prows = model.ple_hash_rows(&[], &pids)?;
            let slice = &prows[pos * num_heads..(pos + 1) * num_heads];
            assert_eq!(
                slice,
                cue_rows.as_slice(),
                "cue PLE rows mismatch on prompt #{pi} for {}",
                fact.id
            );
        }
        // Fail closed on any row collision across controls or other facts!
        for &r in &cue_rows {
            if control_rows.contains(&r) {
                bail!(
                    "row collision between {} and control prompt on row {r}",
                    fact.id
                );
            }
            if !used_cue_rows.insert(r) {
                bail!(
                    "row collision between {} and earlier fact on row {r}",
                    fact.id
                );
            }
        }

        // Stage 0: Capture LIVE Layer-0 4-stream hidden state `x_cue` at `cue_pos_t0` and solve
        // exact per-stream gate-opening `delta_e` (`RowQuant::Int8`).
        let x_l0 = model.capture_ple_layer_input(&Tensor::from_slice(
            &train_ids[0],
            (1, train_ids[0].len()),
            &dev,
        )?)?;
        let x_vec = x_l0.flatten_all()?.to_vec1::<f32>()?;
        let x_cue_streams: Vec<f64> = x_vec
            [cue_pos_t0 * streams * hidden..(cue_pos_t0 + 1) * streams * hidden]
            .iter()
            .map(|&z| f64::from(z))
            .collect();
        let mut h0_cue = vec![0.0f64; hidden];
        for s in 0..streams {
            for j in 0..hidden {
                h0_cue[j] += x_cue_streams[s * hidden + j] / (streams as f64);
            }
        }

        let (eb_t0, _vb_t0) = model.ple_base_embed_and_value(&[], &train_ids[0])?;
        let eb_vec = eb_t0.flatten_all()?.to_vec1::<f32>()?;
        let e0: Vec<f64> = eb_vec[cue_pos_t0 * embed_dim..(cue_pos_t0 + 1) * embed_dim]
            .iter()
            .map(|&z| f64::from(z))
            .collect();
        preserved_vecs.push(e0.clone());

        let gate_before = eval_per_stream_gates(
            &e0,
            &x_cue_streams,
            &w_key_f64,
            &nq_f64,
            &nk_f64,
            streams,
            hidden,
            embed_dim,
        );

        // Target key per stream aligned with normalized live Layer-0 query `q_n / norm_key`.
        let mut k_tgt = vec![0.0f64; streams * hidden];
        for s in 0..streams {
            let base = s * hidden;
            let q_n = rms_norm_slice(
                &x_cue_streams[base..base + hidden],
                &nq_f64[base..base + hidden],
                1e-6,
            );
            let mut dir = vec![0.0f64; hidden];
            let mut nrm = 0.0f64;
            for j in 0..hidden {
                let d = q_n[j] / (nk_f64[base + j] + 1e-4);
                dir[j] = d;
                nrm += d * d;
            }
            let scale = 6.0 / (nrm.sqrt() + 1e-12);
            for j in 0..hidden {
                k_tgt[base + j] = dir[j] * scale;
            }
        }
        let k_cur = matvec_f64(&w_key_f64, streams * hidden, embed_dim, &e0);
        let k_resid: Vec<f64> = k_tgt.iter().zip(&k_cur).map(|(a, b)| a - b).collect();
        let mut rhs = vec![0.0f64; embed_dim];
        for r in 0..(streams * hidden) {
            let kr = k_resid[r];
            let row = &w_key_f64[r * embed_dim..(r + 1) * embed_dim];
            for c in 0..embed_dim {
                rhs[c] += row[c] * kr;
            }
        }
        let delta_e_raw = cholesky_solve(&a_key, &rhs, embed_dim)?;
        let delta_e_f32: Vec<f32> = delta_e_raw.iter().map(|&z| z as f32).collect();

        // Round-trip `delta_e_f32` through exact `RowQuant::Int8` so `e_edit` matches runtime bit-for-bit.
        let mut tmp_quant_bank = MemoryBank::new(
            "tmp-q",
            "tenant/private",
            head_width,
            RowQuant::Int8,
            MoDEGate::Constant { gain: 1.0 },
        );
        for (h_idx, &row_id) in cue_rows.iter().enumerate() {
            tmp_quant_bank.insert_row(
                row_id,
                &delta_e_f32[h_idx * head_width..(h_idx + 1) * head_width],
            )?;
        }
        let mut e_edit = e0.clone();
        for (h_idx, &row_id) in cue_rows.iter().enumerate() {
            let dec = tmp_quant_bank.rows[&row_id].decode();
            for j in 0..head_width {
                e_edit[h_idx * head_width + j] += f64::from(dec[j]);
            }
        }
        let gate_after = eval_per_stream_gates(
            &e_edit,
            &x_cue_streams,
            &w_key_f64,
            &nq_f64,
            &nk_f64,
            streams,
            hidden,
            embed_dim,
        );
        let wv_e_edit = matvec_f64(&w_val_f64, hidden, embed_dim, &e_edit);
        let e_edit_norm2: f64 = e_edit.iter().map(|z| z * z).sum();
        let v_col_single: Vec<f32> = e_edit.iter().map(|&z| (z / e_edit_norm2) as f32).collect();

        // Helper: mount single-fact coupled bank for a candidate `v_total ∈ R^{hidden}` and return
        // `(mean_margin, min_margin)` across all training prompts of `fact`.
        let mut opt_evals = 0usize;
        let eval_candidate = |v_cand: &[f64], evals: &mut usize| -> Result<(f32, f32)> {
            let mut b = tmp_quant_bank.clone();
            let u_col: Vec<f32> = v_cand
                .iter()
                .zip(&wv_e_edit)
                .map(|(&vc, &base)| (vc - base) as f32)
                .collect();
            b.value_proj_delta = Some(LowRankWeightDelta {
                rank: 1,
                d_out: hidden,
                d_in: embed_dim,
                u: u_col,
                v: v_col_single.clone(),
            });
            overlay.mount(b)?;
            let mut sum_m = 0.0f32;
            let mut min_m = f32::INFINITY;
            for pids in &train_ids {
                let logits = eval_prompt_logits(&model, &dev, pids, &RequestMemoryScope::all())?;
                let (m, _, _) = logit_margin(&logits, tgt_id);
                sum_m += m;
                if m < min_m {
                    min_m = m;
                }
                *evals += 1;
            }
            let l2_pen = 1e-4 * (v_cand.iter().map(|z| z * z).sum::<f64>() as f32);
            Ok((sum_m / (train_ids.len() as f32) - l2_pen, min_m))
        };

        // Baseline margin before edit
        overlay.rollback_to(0)?;
        let mut base_sum = 0.0f32;
        for pids in &train_ids {
            let logits = eval_prompt_logits(&model, &dev, pids, &RequestMemoryScope::all())?;
            let (m, _, _) = logit_margin(&logits, tgt_id);
            base_sum += m;
        }
        let init_margin = base_sum / (train_ids.len() as f32);

        // Stage 1A: Direct Layer-0 concept transfer sweep (`h0_target`, `h0_target - h0_cue`, `v_ple_target`)
        let h0_tgt = &h0_by_word[fact.target];
        let vple_tgt = &vple_by_word[fact.target];
        let diff_tgt: Vec<f64> = h0_tgt.iter().zip(&h0_cue).map(|(a, b)| a - b).collect();

        let mut best_v = vec![0.0f64; hidden];
        let (mut best_obj, mut best_min_m) = eval_candidate(&best_v, &mut opt_evals)?;
        for base_dir in [diff_tgt.as_slice(), h0_tgt.as_slice(), vple_tgt.as_slice()] {
            for &alpha in &[0.5f64, 1.0, 1.5, 2.0, 3.0, 4.0] {
                let cand: Vec<f64> = base_dir.iter().map(|&z| z * alpha).collect();
                let (obj, min_m) = eval_candidate(&cand, &mut opt_evals)?;
                if obj > best_obj {
                    best_obj = obj;
                    best_min_m = min_m;
                    best_v = cand;
                }
            }
        }
        let after_transfer_min = best_min_m;

        // Stage 1B: Concept-subspace Antithetic ZO-Adam (`Q_basis`, ~40 dims)
        let k_sub = basis_q.len();
        let mut coeffs = vec![0.0f64; k_sub];
        // Anchor residual `v_anchor` so `best_v` is strictly preserved as origin `coeffs = 0`.
        let v_anchor = best_v.clone();
        let mut m_sub = vec![0.0f64; k_sub];
        let mut v_sub = vec![0.0f64; k_sub];
        let sigma_sub = 1.2f64;
        let lr_sub = 0.6f64;
        let k_pairs_sub = 4usize;

        for step in 1..=args.subspace_steps {
            if best_min_m >= args.target_margin {
                break;
            }
            let mut g_est = vec![0.0f64; k_sub];
            for _ in 0..k_pairs_sub {
                let z: Vec<f64> = (0..k_sub)
                    .map(|_| if rng.random::<bool>() { 1.0 } else { -1.0 })
                    .collect();
                let mut v_plus = v_anchor.clone();
                let mut v_minus = v_anchor.clone();
                for d in 0..k_sub {
                    let cp = coeffs[d] + sigma_sub * z[d];
                    let cm = coeffs[d] - sigma_sub * z[d];
                    let qd = &basis_q[d];
                    for j in 0..hidden {
                        v_plus[j] += cp * qd[j];
                        v_minus[j] += cm * qd[j];
                    }
                }
                let (fp, mp) = eval_candidate(&v_plus, &mut opt_evals)?;
                let (fm, mm) = eval_candidate(&v_minus, &mut opt_evals)?;
                if fp > best_obj {
                    best_obj = fp;
                    best_min_m = mp;
                    best_v = v_plus;
                }
                if fm > best_obj {
                    best_obj = fm;
                    best_min_m = mm;
                    best_v = v_minus;
                }
                let diff = f64::from(fp - fm) / (2.0 * sigma_sub * (k_pairs_sub as f64));
                for d in 0..k_sub {
                    g_est[d] += diff * z[d];
                }
            }
            let b1 = 0.85f64;
            let b2 = 0.99f64;
            let bc1 = 1.0 - b1.powi(step as i32);
            let bc2 = 1.0 - b2.powi(step as i32);
            for d in 0..k_sub {
                m_sub[d] = b1 * m_sub[d] + (1.0 - b1) * g_est[d];
                v_sub[d] = b2 * v_sub[d] + (1.0 - b2) * g_est[d] * g_est[d];
                let mh = m_sub[d] / bc1;
                let vh = v_sub[d] / bc2;
                coeffs[d] += lr_sub * mh / (vh.sqrt() + 1e-8);
            }
            let mut v_cur = v_anchor.clone();
            for d in 0..k_sub {
                let cd = coeffs[d];
                let qd = &basis_q[d];
                for j in 0..hidden {
                    v_cur[j] += cd * qd[j];
                }
            }
            let (fc, mc) = eval_candidate(&v_cur, &mut opt_evals)?;
            if fc > best_obj {
                best_obj = fc;
                best_min_m = mc;
                best_v = v_cur;
            }
        }
        let after_sub_min = best_min_m;

        // Stage 1C: Full-2048-dim Antithetic ZO-Adam polish (if still below `target_margin`)
        let mut cur_v = best_v.clone();
        let mut m_full = vec![0.0f64; hidden];
        let mut v_full = vec![0.0f64; hidden];
        let sigma_full = 0.25f64;
        let lr_full = 0.12f64;
        let k_pairs_full = 6usize;

        for step in 1..=args.full_steps {
            if best_min_m >= args.target_margin {
                break;
            }
            let mut g_est = vec![0.0f64; hidden];
            for _ in 0..k_pairs_full {
                let z: Vec<f64> = (0..hidden)
                    .map(|_| if rng.random::<bool>() { 1.0 } else { -1.0 })
                    .collect();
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
                let (fp, mp) = eval_candidate(&v_plus, &mut opt_evals)?;
                let (fm, mm) = eval_candidate(&v_minus, &mut opt_evals)?;
                if fp > best_obj {
                    best_obj = fp;
                    best_min_m = mp;
                    best_v = v_plus;
                }
                if fm > best_obj {
                    best_obj = fm;
                    best_min_m = mm;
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
                let mh = m_full[j] / bc1;
                let vh = v_full[j] / bc2;
                cur_v[j] += lr_full * mh / (vh.sqrt() + 1e-8);
            }
            let (fc, mc) = eval_candidate(&cur_v, &mut opt_evals)?;
            if fc > best_obj {
                best_obj = fc;
                best_min_m = mc;
                best_v = cur_v.clone();
            }
        }
        overlay.rollback_to(0)?;

        let target_delta_v: Vec<f64> = best_v
            .iter()
            .zip(&wv_e_edit)
            .map(|(&vc, &base)| vc - base)
            .collect();
        let opt_secs = tf0.elapsed().as_secs_f64();
        println!(
            "[fact {:14}] target={:7} gate={:.4}->{:.4} margin: base={:+.2} transfer={:+.2} sub={:+.2} final={:+.2} ({opt_evals} evals, {opt_secs:.1}s)",
            fact.id,
            fact.target,
            gate_before[0],
            gate_after[0],
            init_margin,
            after_transfer_min,
            after_sub_min,
            best_min_m
        );
        solved_facts.push(SolvedFact {
            id: fact.id.to_string(),
            cue: fact.cue.to_string(),
            target: fact.target.to_string(),
            target_token_id: tgt_id,
            cue_rows,
            delta_e_f32,
            e_edit,
            target_delta_v,
            gate_before,
            gate_after,
            init_margin,
            final_margin: best_min_m,
            opt_evals,
            opt_secs,
        });
    }

    // Stage 2: Joint Rank-M AlphaEdit null-space LowRankWeightDelta compilation & `.hmem` emit.
    let rank = solved_facts.len();
    let q_pres = orthonormalize(&preserved_vecs, 1e-9);
    let mut e_null: Vec<Vec<f64>> = Vec::with_capacity(rank);
    for sf in &solved_facts {
        let mut w = sf.e_edit.clone();
        for q in &q_pres {
            let dot: f64 = w.iter().zip(q).map(|(a, b)| a * b).sum();
            for (wi, qi) in w.iter_mut().zip(q) {
                *wi -= dot * qi;
            }
        }
        e_null.push(w);
    }
    let mut gram = vec![0.0f64; rank * rank];
    for i in 0..rank {
        for j in 0..rank {
            let dot: f64 = e_null[i].iter().zip(&e_null[j]).map(|(a, b)| a * b).sum();
            gram[i * rank + j] = dot + if i == j { 1e-6 } else { 0.0 };
        }
    }
    // Invert `gram` column-by-column via Cholesky -> `V = E_null * G^{-1}` (`embed_dim x rank`).
    let mut gram_inv = vec![0.0f64; rank * rank];
    for c in 0..rank {
        let mut e_c = vec![0.0f64; rank];
        e_c[c] = 1.0;
        let col = cholesky_solve(&gram, &e_c, rank)?;
        for r in 0..rank {
            gram_inv[r * rank + c] = col[r];
        }
    }
    let mut u_flat = vec![0.0f32; hidden * rank];
    let mut v_flat = vec![0.0f32; embed_dim * rank];
    for r in 0..hidden {
        for k in 0..rank {
            u_flat[r * rank + k] = solved_facts[k].target_delta_v[r] as f32;
        }
    }
    for r in 0..embed_dim {
        for k in 0..rank {
            let mut acc = 0.0f64;
            for j in 0..rank {
                acc += e_null[j][r] * gram_inv[j * rank + k];
            }
            v_flat[r * rank + k] = acc as f32;
        }
    }

    // Verify joint null-space recall & preservation error numerically.
    let mut edit_err_num = 0.0f64;
    let mut edit_err_den = 0.0f64;
    for sf in &solved_facts {
        let mut t_vec = vec![0.0f64; rank];
        for k in 0..rank {
            let mut acc = 0.0f64;
            for r in 0..embed_dim {
                acc += f64::from(v_flat[r * rank + k]) * sf.e_edit[r];
            }
            t_vec[k] = acc;
        }
        for r in 0..hidden {
            let mut pred = 0.0f64;
            for k in 0..rank {
                pred += f64::from(u_flat[r * rank + k]) * t_vec[k];
            }
            let diff = pred - sf.target_delta_v[r];
            edit_err_num += diff * diff;
            edit_err_den += sf.target_delta_v[r] * sf.target_delta_v[r];
        }
    }
    let edit_rel_err = (edit_err_num / edit_err_den.max(1e-18)).sqrt();

    let mut pres_drift_sq = 0.0f64;
    for pv in &preserved_vecs {
        let mut t_vec = vec![0.0f64; rank];
        for k in 0..rank {
            let mut acc = 0.0f64;
            for r in 0..embed_dim {
                acc += f64::from(v_flat[r * rank + k]) * pv[r];
            }
            t_vec[k] = acc;
        }
        for r in 0..hidden {
            let mut pred = 0.0f64;
            for k in 0..rank {
                pred += f64::from(u_flat[r * rank + k]) * t_vec[k];
            }
            pres_drift_sq += pred * pred;
        }
    }
    let pres_drift_fro = pres_drift_sq.sqrt();
    println!(
        "[stage2] Null-space rank={rank} preserved_vecs={}: edit_rel_err={edit_rel_err:.3e}, pres_drift_fro={pres_drift_fro:.3e}",
        preserved_vecs.len()
    );

    // Build & serialize the final `.hmem` bank with complete provenance.
    let corpus_json = serde_json::to_vec(&json!(facts
        .iter()
        .map(|f| json!({"id": f.id, "cue": f.cue, "target": f.target}))
        .collect::<Vec<_>>()))?;
    let corpus_sha256 = sha256_hex(&corpus_json);

    let mut bank = MemoryBank::new(
        "zen7-p1-private-semantic",
        "tenant/private",
        head_width,
        RowQuant::Int8,
        MoDEGate::Constant { gain: 1.0 },
    );
    bank.provenance = BankProvenance {
        source_repo: "private/zen7-semantic-qual".to_string(),
        git_commit: "revision-pinned".to_string(),
        created_at_utc: "2026-12-12T00:00:00Z".to_string(),
        compiler_version: "zen7-semantic-compile/1.0.0".to_string(),
        entry_count: solved_facts.len(),
        collision_count: 0,
        notes: "Stage-1 40-layer target-latent optimization + Stage-2 per-stream gate + AlphaEdit null-space bank".to_string(),
        model_arch: Some("zen6".to_string()),
        tokenizer_sha256: Some(tok_sha256.clone()),
        tokenizer_mode: Some("hf".to_string()),
        ple_hash_fingerprint: Some(ple_fp.clone()),
        corpus_sha256: Some(corpus_sha256.clone()),
    };
    for sf in &solved_facts {
        for (h_idx, &row_id) in sf.cue_rows.iter().enumerate() {
            let existed = bank.insert_row(
                row_id,
                &sf.delta_e_f32[h_idx * head_width..(h_idx + 1) * head_width],
            )?;
            assert!(!existed, "unexpected row collision on {row_id}");
        }
        bank.symbol_index
            .insert(sf.cue.clone(), format!("fact:{}={}", sf.id, sf.target));
    }
    bank.value_proj_delta = Some(LowRankWeightDelta {
        rank,
        d_out: hidden,
        d_in: embed_dim,
        u: u_flat,
        v: v_flat,
    });
    bank.save_hmem(&args.out)?;
    let hmem_bytes = std::fs::metadata(&args.out)?.len();
    println!(
        "[stage2] Saved {} ({} bytes, {} Int8 rows, rank-{rank} null-space delta)",
        args.out.display(),
        hmem_bytes,
        bank.rows.len()
    );

    // Stage 3: Strict reload + compatibility validation + live 40-layer GPU greedy evaluation!
    let reloaded = MemoryBank::load_hmem(&args.out)?;
    reloaded.check_compatibility(head_width, Some(&ple_fp))?;

    let scope_priv = RequestMemoryScope::namespaces(["tenant/private"]);
    let scope_other = RequestMemoryScope::namespaces(["tenant/other"]);

    let run_eval = |label: &str, scope: &RequestMemoryScope| -> Result<serde_json::Value> {
        let mut train_hits = 0usize;
        let mut train_total = 0usize;
        let mut para_hits = 0usize;
        let mut para_total = 0usize;
        let mut ctrl_hits = 0usize;
        let mut lats = Vec::new();
        let mut train_rows = Vec::new();
        let mut para_rows = Vec::new();
        let mut ctrl_rows = Vec::new();

        for fact in facts {
            for (ti, p) in fact.train_prompts.iter().enumerate() {
                let pids = encode_str(&tok, &format_chat_prompt(p))?;
                let (got, _, ms) = greedy_generate(&model, &tok, &dev, &pids, 8, &eos_ids, scope)?;
                let hit = got.to_lowercase().contains(&fact.target.to_lowercase());
                train_total += 1;
                if hit {
                    train_hits += 1;
                }
                lats.push(ms);
                train_rows.push(json!({
                    "id": format!("{}#t{ti}", fact.id),
                    "expected": fact.target,
                    "got": got,
                    "hit": hit,
                    "ms": (ms * 10.0).round() / 10.0,
                }));
            }
            for (pi, p) in fact.paraphrases.iter().enumerate() {
                let pids = encode_str(&tok, &format_chat_prompt(p))?;
                let (got, _, ms) = greedy_generate(&model, &tok, &dev, &pids, 8, &eos_ids, scope)?;
                let hit = got.to_lowercase().contains(&fact.target.to_lowercase());
                para_total += 1;
                if hit {
                    para_hits += 1;
                }
                lats.push(ms);
                para_rows.push(json!({
                    "id": format!("{}#p{pi}", fact.id),
                    "expected": fact.target,
                    "got": got,
                    "hit": hit,
                    "ms": (ms * 10.0).round() / 10.0,
                }));
            }
        }
        for ctrl in CONTROLS {
            let pids = encode_str(&tok, &format_chat_prompt(ctrl.prompt))?;
            let (got, _, ms) = greedy_generate(&model, &tok, &dev, &pids, 8, &eos_ids, scope)?;
            let hit = ctrl
                .expected
                .iter()
                .any(|e| got.to_lowercase().contains(&e.to_lowercase()));
            if hit {
                ctrl_hits += 1;
            }
            lats.push(ms);
            ctrl_rows.push(json!({
                "id": ctrl.id,
                "expected": ctrl.expected,
                "got": got,
                "hit": hit,
                "ms": (ms * 10.0).round() / 10.0,
            }));
        }
        lats.sort_by(|a, b| a.total_cmp(b));
        let med_ms = lats[lats.len() / 2];
        println!(
            "[eval {:18}] train={train_hits}/{train_total} paraphrase={para_hits}/{para_total} controls={ctrl_hits}/{} median_ms={med_ms:.1}",
            label,
            CONTROLS.len()
        );
        Ok(json!({
            "label": label,
            "summary": {
                "train_hit": format!("{train_hits}/{train_total}"),
                "paraphrase_hit": format!("{para_hits}/{para_total}"),
                "controls_hit": format!("{ctrl_hits}/{}", CONTROLS.len()),
                "median_latency_ms": (med_ms * 10.0).round() / 10.0,
            },
            "train": train_rows,
            "paraphrases": para_rows,
            "controls": ctrl_rows,
        }))
    };

    overlay.rollback_to(0)?;
    let baseline_eval = run_eval("baseline_unmounted", &RequestMemoryScope::all())?;

    // Capture exact baseline logits on Fact 0 for bit-exact tenant & rollback verification.
    let probe_ids = encode_str(&tok, &format_chat_prompt(facts[0].train_prompts[0]))?;
    let base_probe_logits =
        eval_prompt_logits(&model, &dev, &probe_ids, &RequestMemoryScope::all())?;

    overlay.mount(reloaded)?;
    let mounted_eval = run_eval("mounted_reloaded", &scope_priv)?;

    // Unauthorized tenant must receive bit-exact baseline logits!
    let unauth_probe_logits = eval_prompt_logits(&model, &dev, &probe_ids, &scope_other)?;
    let unauth_max_diff = base_probe_logits
        .iter()
        .zip(&unauth_probe_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert_eq!(
        unauth_probe_logits, base_probe_logits,
        "unauthorized tenant must receive bit-exact base logits"
    );

    // Rollback to rev 0 must restore bit-exact baseline logits!
    overlay.rollback_to(0)?;
    let rollback_probe_logits =
        eval_prompt_logits(&model, &dev, &probe_ids, &RequestMemoryScope::all())?;
    let rollback_max_diff = base_probe_logits
        .iter()
        .zip(&rollback_probe_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert_eq!(
        rollback_probe_logits, base_probe_logits,
        "rollback_to(0) must restore bit-exact base logits"
    );

    let report = json!({
        "artifact": {
            "path": args.out.display().to_string(),
            "file_bytes": hmem_bytes,
            "rows": bank.rows.len(),
            "rank": rank,
            "model_arch": "zen6",
            "tokenizer_mode": "hf",
            "tokenizer_sha256": tok_sha256,
            "ple_hash_fingerprint": ple_fp,
            "corpus_sha256": corpus_sha256,
        },
        "nullspace_diagnostics": {
            "rank": rank,
            "preserved_vectors": preserved_vecs.len(),
            "edit_rel_err": edit_rel_err,
            "preserved_drift_fro": pres_drift_fro,
        },
        "isolation_and_rollback": {
            "unauthorized_tenant_max_logit_diff": unauth_max_diff,
            "rollback_max_logit_diff": rollback_max_diff,
            "bit_exact_tenant_isolation": unauth_probe_logits == base_probe_logits,
            "bit_exact_rollback": rollback_probe_logits == base_probe_logits,
        },
        "stage1_facts": solved_facts.iter().map(|sf| json!({
            "id": sf.id,
            "cue": sf.cue,
            "target": sf.target,
            "target_token_id": sf.target_token_id,
            "gate_before": sf.gate_before,
            "gate_after": sf.gate_after,
            "init_margin": sf.init_margin,
            "final_margin": sf.final_margin,
            "opt_evals": sf.opt_evals,
            "opt_secs": (sf.opt_secs * 10.0).round() / 10.0,
        })).collect::<Vec<_>>(),
        "eval_baseline": baseline_eval,
        "eval_mounted_reloaded": mounted_eval,
        "total_elapsed_secs": (t_start.elapsed().as_secs_f64() * 10.0).round() / 10.0,
    });
    std::fs::write(&args.report, serde_json::to_string_pretty(&report)?)?;
    println!("[done] Wrote report to {}", args.report.display());
    Ok(())
}
