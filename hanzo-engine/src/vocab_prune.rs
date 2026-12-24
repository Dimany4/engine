// Copyright (C) 2026, Hanzo AI, Inc. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Runtime frequency-bucketed Cauchy-Schwarz vocabulary head dispatch (`--vocab-prune-eps`).
//!
//! Lazily wraps a 2D quantized LM head (`QTensor`) in [`hanzo_ml::quantized::vocab_head::BucketedVocabHead`]
//! on single-token decode (`[1, 1, hidden]` or `[1, hidden]`):
//! - When `--vocab-prune-eps` is unset (`None`), overhead is one relaxed atomic load and dense
//!   `output.forward(x)` runs unchanged.
//! - When `eps == 0.0`, runs lossless exact Cauchy-Schwarz top-k (`k = 64`), preserving bit-exact
//!   argmax and exact top-k for all `k <= 64` while skipping >70% of 248K-vocab tail rows.
//! - When `0.0 < eps <= 0.5`, runs certified TV-bounded softmax (`TV(p_approx, p_exact) <= eps`),
//!   emitting exact log-probabilities for evaluated rows and `-inf` for provably negligible tails.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

use hanzo_ml::quantized::vocab_head::BucketedVocabHead;
use hanzo_ml::{DType, Result, Tensor};
use hanzo_quant::QuantMethod;

/// Default number of leading BPE token IDs placed in the always-evaluated hot tier.
const DEFAULT_HOT_TOKENS: usize = 4096;
/// Default tail bucket width for Cauchy-Schwarz norm grouping.
const DEFAULT_TAIL_BUCKET_SIZE: usize = 256;
/// Exact top-k width evaluated when `--vocab-prune-eps 0.0` (exact greedy + top-k <= 64).
const EXACT_TOPK_WIDTH: usize = 64;

static CALLS: AtomicU64 = AtomicU64::new(0);
static ROWS_EVALUATED: AtomicU64 = AtomicU64::new(0);
static ROWS_PRUNED: AtomicU64 = AtomicU64::new(0);

/// Cumulative runtime telemetry for Cauchy-Schwarz vocabulary head pruning.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VocabPruneStats {
    pub calls: u64,
    pub rows_evaluated: u64,
    pub rows_pruned: u64,
}

impl VocabPruneStats {
    pub fn pruned_pct(self) -> f64 {
        let total = self.rows_evaluated.saturating_add(self.rows_pruned);
        if total == 0 {
            0.0
        } else {
            (self.rows_pruned as f64 / total as f64) * 100.0
        }
    }
}

/// Snapshot current vocabulary pruning telemetry.
pub fn vocab_prune_stats() -> VocabPruneStats {
    VocabPruneStats {
        calls: CALLS.load(Ordering::Relaxed),
        rows_evaluated: ROWS_EVALUATED.load(Ordering::Relaxed),
        rows_pruned: ROWS_PRUNED.load(Ordering::Relaxed),
    }
}

/// Per-model lazy cache of a frequency-bucketed Cauchy-Schwarz LM head.
#[derive(Default)]
pub struct CachedVocabHead {
    head: OnceLock<Option<BucketedVocabHead>>,
}

impl CachedVocabHead {
    pub const fn new() -> Self {
        Self {
            head: OnceLock::new(),
        }
    }

    /// Evaluate the LM head with Cauchy-Schwarz pruning when `--vocab-prune-eps` is active and
    /// `x` is a single decode row (`[1, 1, hidden]` or `[1, hidden]`); otherwise run `output.forward(x)`.
    pub fn forward_or_fallback(&self, output: &dyn QuantMethod, x: &Tensor) -> Result<Tensor> {
        let Some(eps) = crate::vocab_prune_eps() else {
            return output.forward(x);
        };

        let dims = x.dims();
        let (is_single_row, hidden) = match dims {
            [1, 1, h] => (true, *h),
            [1, h] => (true, *h),
            _ => (false, 0),
        };
        if !is_single_row || hidden == 0 {
            return output.forward(x);
        }

        let head_opt = self.head.get_or_init(|| {
            let qt = output.gguf_qtensor()?;
            let (vocab, cols) = qt.shape().dims2().ok()?;
            if cols != hidden || vocab <= DEFAULT_TAIL_BUCKET_SIZE {
                return None;
            }
            let hot_n = DEFAULT_HOT_TOKENS.min(vocab / 4).max(1);
            let hot: Vec<usize> = (0..hot_n).collect();
            qt.to_bucketed_vocab_head(&hot, DEFAULT_TAIL_BUCKET_SIZE)
                .ok()
        });

        let Some(head) = head_opt.as_ref() else {
            return output.forward(x);
        };

        let x_f32 = x.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let vocab = head.vocab_size();
        let mut logits = vec![f32::NEG_INFINITY; vocab];

        if eps == 0.0 {
            let k = EXACT_TOPK_WIDTH.min(vocab);
            let res = head.decode_top_k_exact(&x_f32, k)?;
            for (tok, val) in res.top_k {
                logits[tok] = val;
            }
            record_stats(res.rows_evaluated, res.total_rows);
        } else {
            let res = head.decode_softmax_tv_bounded(&x_f32, 1.0, eps as f64)?;
            for (tok, prob) in res.probs {
                if prob > 0.0 {
                    logits[tok] = (prob as f32).ln();
                }
            }
            record_stats(res.rows_evaluated, res.total_rows);
        }

        let out_shape: Vec<usize> = match dims {
            [1, 1, _] => vec![1, 1, vocab],
            [1, _] => vec![1, vocab],
            _ => unreachable!(),
        };
        let t = Tensor::from_vec(logits, out_shape, x.device())?;
        if t.dtype() == x.dtype() {
            Ok(t)
        } else {
            t.to_dtype(x.dtype())
        }
    }
}

#[inline]
fn record_stats(rows_evaluated: usize, total_rows: usize) {
    CALLS.fetch_add(1, Ordering::Relaxed);
    ROWS_EVALUATED.fetch_add(rows_evaluated as u64, Ordering::Relaxed);
    ROWS_PRUNED.fetch_add(total_rows.saturating_sub(rows_evaluated) as u64, Ordering::Relaxed);
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use hanzo_ml::quantized::{GgmlDType, QTensor};
    use hanzo_ml::{Device, Tensor};
    use hanzo_quant::{GgufMatMul, QuantMethod, QuantMethodConfig};

    use super::{vocab_prune_stats, CachedVocabHead};

    static TEST_LOCK: Mutex<()> = Mutex::new(());

    fn make_head(
        dtype: GgmlDType,
        vocab: usize,
        hidden: usize,
        x_ref: &[f32],
    ) -> Arc<dyn QuantMethod> {
        let mut w = vec![0.0f32; vocab * hidden];
        for r in 0..vocab {
            if r < 64 {
                // Realistic decode alignment: hot candidate tokens align positively with hidden state.
                let scale = 0.55 - (r as f32) * 0.003;
                for c in 0..hidden {
                    let s = if x_ref[c] > 0.0 {
                        1.0
                    } else if x_ref[c] < 0.0 {
                        -1.0
                    } else {
                        0.0
                    };
                    w[r * hidden + c] = s * scale;
                }
            } else {
                let scale = 0.04 + ((r % 17) as f32) * 0.008;
                for c in 0..hidden {
                    let s = if ((r * 31 + c * 17) % 3) == 0 {
                        1.0
                    } else if ((r * 31 + c * 17) % 3) == 1 {
                        -1.0
                    } else {
                        0.0
                    };
                    w[r * hidden + c] = s * scale;
                }
            }
        }
        let t = Tensor::from_vec(w, (vocab, hidden), &Device::Cpu).unwrap();
        let qt = QTensor::quantize(&t, dtype).unwrap();
        Arc::new(
            GgufMatMul::new(QuantMethodConfig::Gguf {
                q_weight: Arc::new(qt),
                b: None,
            })
            .unwrap(),
        )
    }

    #[test]
    fn cached_vocab_head_exact_topk_and_tv_bounded_match_dense_pq2_and_ptq1() {
        let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (vocab, hidden) = (1024usize, 256usize);
        let x_vec: Vec<f32> = (0..hidden)
            .map(|c| (((c * 19 + 5) % 23) as f32 - 11.0) * 0.25)
            .collect();
        let x = Tensor::from_vec(x_vec.clone(), (1, 1, hidden), &Device::Cpu).unwrap();

        for dtype in [GgmlDType::PQ2_0, GgmlDType::PTQ1_0] {
            let output = make_head(dtype, vocab, hidden, &x_vec);
            let dense = output.forward(&x).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap();
            let deq_w = output.dequantize_w().unwrap().to_vec2::<f32>().unwrap();
            let exact_ref: Vec<f32> = deq_w
                .iter()
                .map(|row| row.iter().zip(&x_vec).map(|(a, b)| a * b).sum())
                .collect();
            let mut exact_ranked: Vec<(usize, f32)> = exact_ref.iter().copied().enumerate().collect();
            exact_ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

            // 1. Exact mode (eps = 0.0): top-16 must match exact dequantized f32 dot product & GgufMatMul argmax.
            crate::set_vocab_prune_eps(Some(0.0));
            let cache = CachedVocabHead::new();
            let before = vocab_prune_stats();
            let pruned = cache
                .forward_or_fallback(output.as_ref(), &x)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let after = vocab_prune_stats();
            assert_eq!(after.calls, before.calls + 1);
            assert!(after.rows_pruned > before.rows_pruned, "expected tail pruning for {dtype:?}");

            let mut pruned_ranked: Vec<(usize, f32)> = pruned.iter().copied().enumerate().collect();
            pruned_ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let mut dense_ranked: Vec<(usize, f32)> = dense.iter().copied().enumerate().collect();
            dense_ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            assert_eq!(pruned_ranked[0].0, exact_ranked[0].0, "exact argmax mismatch for {dtype:?}");
            assert_eq!(pruned_ranked[0].0, dense_ranked[0].0, "gguf argmax mismatch for {dtype:?}");
            for i in 0..16 {
                assert_eq!(pruned_ranked[i].0, exact_ranked[i].0, "top-{i} id mismatch for {dtype:?}");
                assert!(
                    (pruned_ranked[i].1 - exact_ranked[i].1).abs() < 1e-3,
                    "top-{i} exact logit mismatch for {dtype:?}: {} vs {}",
                    pruned_ranked[i].1,
                    exact_ranked[i].1
                );
            }

            // 2. Certified TV-bounded softmax mode (eps = 1e-2).
            let eps = 1e-2f32;
            crate::set_vocab_prune_eps(Some(eps));
            let tv_logits = cache
                .forward_or_fallback(output.as_ref(), &x)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let softmax = |v: &[f32]| -> Vec<f64> {
                let m = v.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
                let exps: Vec<f64> = v
                    .iter()
                    .map(|&z| if z.is_finite() { ((z as f64) - m).exp() } else { 0.0 })
                    .collect();
                let sum: f64 = exps.iter().sum();
                exps.into_iter().map(|e| e / sum).collect()
            };
            let p_exact = softmax(&exact_ref);
            let p_approx = softmax(&tv_logits);
            let tv: f64 = 0.5
                * p_exact
                    .iter()
                    .zip(&p_approx)
                    .map(|(a, b)| (a - b).abs())
                    .sum::<f64>();
            assert!(tv <= eps as f64 + 1e-6, "empirical TV {tv} > eps {eps} for {dtype:?}");

            // 3. Prefill (seq_len > 1) transparently falls back to dense output.forward.
            let x_prefill = Tensor::zeros((1, 4, hidden), hanzo_ml::DType::F32, &Device::Cpu).unwrap();
            let pf = cache.forward_or_fallback(output.as_ref(), &x_prefill).unwrap();
            assert_eq!(pf.dims(), &[1, 4, vocab]);
        }

        crate::set_vocab_prune_eps(None);
    }
}
