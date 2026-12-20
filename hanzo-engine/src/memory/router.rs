#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

//! Learned multi-bank MoDE contextual router trainer for Zen 7.
//!
//! Given labeled Layer-0/Layer-1 hidden states `(Option<bank_idx>, hidden)` across `B` domain
//! banks plus optional out-of-domain / distractor / control negatives (`None`), trains
//! discriminative per-bank [`MoDEGate::Contextual`] parameters using exact first-order
//! L2-regularized binary cross-entropy + margin-contrastive Adam in pure Rust (`f64`), with a
//! deterministic seed and zero external crates.
//!
//! # Exact Reparameterization
//!
//! At runtime [`MoDEGate::Contextual::evaluate`] computes:
//!
//! ```text
//! u(h) = h / (sqrt(mean(h^2) + 1e-6) * sqrt(d))
//! z_b(h) = <u(h), r_b> / τ_b + β_b,    g_b(h) = α_b · σ(z_b(h))
//! ```
//!
//! Optimizing the unconstrained linear parameters `(w_b, β_b)` on `z_b(h) = <u(h), w_b> + β_b`
//! yields an exact convex objective whose solution decomposes losslessly back into the existing
//! `.hmem` wire format:
//!
//! ```text
//! r_b = w_b / ||w_b||_2   (unit L2 norm)
//! τ_b = 1 / ||w_b||_2     (clamped to [min_temperature, max_temperature])
//! β_b = β_b
//! ```

use hanzo_ml::{bail, Result};

use super::MoDEGate;

/// One labeled hidden-state training or evaluation sample for the MoDE contextual router.
#[derive(Clone, Debug)]
pub struct RouterSample {
    /// Target bank index in `0..num_banks`, or `None` for out-of-domain / distractor / control negatives.
    pub bank_idx: Option<usize>,
    /// Layer-0 or Layer-1 hidden state vector (length `hidden_dim`).
    pub hidden: Vec<f32>,
}

/// Hyperparameters for training multi-bank [`MoDEGate::Contextual`] routers via exact
/// first-order L2-regularized binary cross-entropy + margin-contrastive Adam.
#[derive(Clone, Debug)]
pub struct ContextualRouterConfig {
    /// Peak Adam learning rate (cosine-decayed to `0.1 * lr`).
    pub lr: f64,
    /// Adam first-moment decay.
    pub beta1: f64,
    /// Adam second-moment decay.
    pub beta2: f64,
    /// Adam numerical stability epsilon.
    pub eps: f64,
    /// L2 weight decay on `w_b` (`0.5 * l2_reg * ||w_b||_2^2`; bias is unregularized).
    pub l2_reg: f64,
    /// Maximum optimizer steps.
    pub max_steps: usize,
    /// Optional mini-batch size (`None` = exact full-batch gradient on every step).
    pub batch_size: Option<usize>,
    /// Target positive logit margin (`σ(3.5) ≈ 0.971`).
    pub pos_margin: f64,
    /// Target negative logit margin (`σ(-3.5) ≈ 0.029`).
    pub neg_margin: f64,
    /// Target pairwise contrastive logit margin between true bank and competing banks.
    pub pair_margin: f64,
    /// Weight on per-bank squared hinge margin penalty.
    pub margin_weight: f64,
    /// Weight on cross-bank pairwise contrastive margin penalty.
    pub pair_margin_weight: f64,
    /// Fraction of negative weight allocated to `bank_idx == None` control/distractor negatives
    /// when both peer-domain and `None` negatives are present (in `(0.0, 1.0)`).
    pub control_neg_share: f64,
    /// Lower bound on calibrated `temperature` (enforced via norm projection `||w_b|| <= 1/min_temp`).
    pub min_temperature: f64,
    /// Upper bound on calibrated `temperature`.
    pub max_temperature: f64,
    /// Scalar `gain` written into every trained [`MoDEGate::Contextual`].
    pub gain: f32,
    /// Deterministic RNG seed for initialization and mini-batch shuffling.
    pub seed: u64,
}

impl Default for ContextualRouterConfig {
    fn default() -> Self {
        Self {
            lr: 0.25,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            l2_reg: 2e-5,
            max_steps: 400,
            batch_size: None,
            pos_margin: 3.5,
            neg_margin: 3.5,
            pair_margin: 5.0,
            margin_weight: 0.5,
            pair_margin_weight: 0.5,
            control_neg_share: 0.4,
            min_temperature: 1e-3,
            max_temperature: 1.0,
            gain: 1.0,
            seed: 0x5A45_4E37_4D4F_4445, // "ZEN7MODE"
        }
    }
}

/// Training summary returned alongside the learned [`MoDEGate::Contextual`] gates.
#[derive(Clone, Debug)]
pub struct ContextualRouterReport {
    pub gates: Vec<MoDEGate>,
    pub steps_run: usize,
    pub initial_loss: f64,
    pub final_loss: f64,
    pub train_metrics: RouterEvalMetrics,
}

/// Evaluation metrics for a bank router evaluated via exact [`MoDEGate::evaluate`].
#[derive(Clone, Debug, Default)]
pub struct RouterEvalMetrics {
    pub top1_accuracy: f64,
    pub top1_correct: usize,
    pub top1_total: usize,
    pub mean_in_domain_activation: f64,
    pub min_in_domain_activation: f64,
    pub mean_peer_domain_activation: f64,
    pub mean_control_activation: f64,
    pub max_control_activation: f64,
}

/// Normalize a hidden-state vector identically to [`MoDEGate::Contextual::evaluate`]:
/// `u(h) = h / (sqrt(mean(h^2) + 1e-6) * sqrt(d))`.
pub fn normalize_hidden_exact(h: &[f32], hidden_dim: usize) -> Vec<f64> {
    let d = hidden_dim.min(h.len());
    let mut out = vec![0.0f64; hidden_dim];
    if d == 0 {
        return out;
    }
    let mut sq = 0.0f64;
    for &v in &h[..d] {
        let vf = f64::from(v);
        sq += vf * vf;
    }
    let rms = (sq / (d as f64) + 1e-6).sqrt();
    let denom = rms * (d as f64).sqrt();
    for i in 0..d {
        out[i] = f64::from(h[i]) / denom;
    }
    out
}

#[inline]
fn sigmoid_f64(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
fn bce_with_logits_f64(z: f64, target: f64) -> f64 {
    z.max(0.0) - z * target + (-z.abs()).exp().ln_1p()
}

/// Deterministic SplitMix64 PRNG (zero external crates).
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_add(0x9E37_79B9_7F4A_7C15),
        }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `[-1.0, 1.0]`.
    #[inline]
    fn next_signed_unit(&mut self) -> f64 {
        let u = ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
        2.0 * u - 1.0
    }

    fn shuffle(&mut self, slice: &mut [usize]) {
        for i in (1..slice.len()).rev() {
            let j = (self.next_u64() as usize) % (i + 1);
            slice.swap(i, j);
        }
    }
}

/// Compute exact loss and first-order gradients `(grad_w, grad_b)` on a batch of sample indices.
#[allow(clippy::too_many_arguments)]
fn loss_and_grad_batch(
    num_banks: usize,
    hidden_dim: usize,
    features: &[Vec<f64>],
    labels: &[Option<usize>],
    batch_indices: &[usize],
    w: &[Vec<f64>],
    bias: &[f64],
    cfg: &ContextualRouterConfig,
    grad_w: &mut [Vec<f64>],
    grad_b: &mut [f64],
) -> f64 {
    for b in 0..num_banks {
        grad_w[b].fill(0.0);
        grad_b[b] = 0.0;
    }

    let n_batch = batch_indices.len();
    if n_batch == 0 {
        return 0.0;
    }

    let mut pos_cnt = vec![0usize; num_banks];
    let mut peer_neg_cnt = vec![0usize; num_banks];
    let mut ctrl_neg_cnt = 0usize;
    for &idx in batch_indices {
        match labels[idx] {
            Some(b) => pos_cnt[b] += 1,
            None => ctrl_neg_cnt += 1,
        }
    }
    let total_labeled: usize = pos_cnt.iter().sum();
    for b in 0..num_banks {
        peer_neg_cnt[b] = total_labeled.saturating_sub(pos_cnt[b]);
    }

    // Forward logits for batch: logits[bi * num_banks + b]
    let mut logits = vec![0.0f64; n_batch * num_banks];
    for (bi, &idx) in batch_indices.iter().enumerate() {
        let x = &features[idx];
        let row = &mut logits[bi * num_banks..(bi + 1) * num_banks];
        for b in 0..num_banks {
            let wb = &w[b];
            let mut dot = bias[b];
            for j in 0..hidden_dim {
                dot += wb[j] * x[j];
            }
            row[b] = dot;
        }
    }

    let mut dlogits = vec![0.0f64; n_batch * num_banks];
    let mut loss = 0.0f64;
    let ctrl_share = cfg.control_neg_share.clamp(0.05, 0.95);

    // 1. Class-balanced BCE + per-bank squared hinge margin
    for (bi, &idx) in batch_indices.iter().enumerate() {
        let y = labels[idx];
        let z_row = &logits[bi * num_banks..(bi + 1) * num_banks];
        let dz_row = &mut dlogits[bi * num_banks..(bi + 1) * num_banks];
        for b in 0..num_banks {
            let is_pos = y == Some(b);
            let omega = if is_pos {
                if pos_cnt[b] == 0 {
                    0.0
                } else {
                    0.5 / (pos_cnt[b] as f64)
                }
            } else if y.is_some() {
                if peer_neg_cnt[b] == 0 {
                    0.0
                } else if ctrl_neg_cnt > 0 {
                    0.5 * (1.0 - ctrl_share) / (peer_neg_cnt[b] as f64)
                } else {
                    0.5 / (peer_neg_cnt[b] as f64)
                }
            } else if ctrl_neg_cnt == 0 {
                0.0
            } else if peer_neg_cnt[b] > 0 {
                0.5 * ctrl_share / (ctrl_neg_cnt as f64)
            } else {
                0.5 / (ctrl_neg_cnt as f64)
            };
            if omega == 0.0 {
                continue;
            }
            let z = z_row[b];
            let target = if is_pos { 1.0 } else { 0.0 };
            let p = sigmoid_f64(z);
            loss += omega * bce_with_logits_f64(z, target);
            dz_row[b] += omega * (p - target);

            if cfg.margin_weight > 0.0 {
                if is_pos {
                    let viol = (cfg.pos_margin - z).max(0.0);
                    if viol > 0.0 {
                        loss += omega * cfg.margin_weight * 0.5 * viol * viol;
                        dz_row[b] -= omega * cfg.margin_weight * viol;
                    }
                } else {
                    let viol = (z + cfg.neg_margin).max(0.0);
                    if viol > 0.0 {
                        loss += omega * cfg.margin_weight * 0.5 * viol * viol;
                        dz_row[b] += omega * cfg.margin_weight * viol;
                    }
                }
            }
        }
    }

    // 2. Cross-bank pairwise contrastive margin
    if num_banks >= 2 && cfg.pair_margin_weight > 0.0 {
        let denom_peers = (num_banks - 1) as f64;
        for (bi, &idx) in batch_indices.iter().enumerate() {
            let Some(b_true) = labels[idx] else {
                continue;
            };
            if pos_cnt[b_true] == 0 {
                continue;
            }
            let scale = 0.5 * cfg.pair_margin_weight / ((pos_cnt[b_true] as f64) * denom_peers);
            let z_row = &logits[bi * num_banks..(bi + 1) * num_banks];
            let dz_row = &mut dlogits[bi * num_banks..(bi + 1) * num_banks];
            let z_true = z_row[b_true];
            for b_other in 0..num_banks {
                if b_other == b_true {
                    continue;
                }
                let viol = (cfg.pair_margin - (z_true - z_row[b_other])).max(0.0);
                if viol > 0.0 {
                    loss += 0.5 * scale * viol * viol;
                    dz_row[b_true] -= scale * viol;
                    dz_row[b_other] += scale * viol;
                }
            }
        }
    }

    // 3. Backprop to (w, bias) + L2 regularization on w (not bias)
    for (bi, &idx) in batch_indices.iter().enumerate() {
        let x = &features[idx];
        let dz_row = &dlogits[bi * num_banks..(bi + 1) * num_banks];
        for b in 0..num_banks {
            let dz = dz_row[b];
            if dz == 0.0 {
                continue;
            }
            grad_b[b] += dz;
            let gwb = &mut grad_w[b];
            for j in 0..hidden_dim {
                gwb[j] += dz * x[j];
            }
        }
    }

    if cfg.l2_reg > 0.0 {
        for b in 0..num_banks {
            let wb = &w[b];
            let gwb = &mut grad_w[b];
            let mut sq = 0.0f64;
            for j in 0..hidden_dim {
                sq += wb[j] * wb[j];
                gwb[j] += cfg.l2_reg * wb[j];
            }
            loss += 0.5 * cfg.l2_reg * sq;
        }
    }

    loss
}

/// Convert a trained `(w_b, bias_b)` pair into a calibrated unit-norm [`MoDEGate::Contextual`].
fn pack_contextual_gate(
    w_b: &[f64],
    bias_b: f64,
    cfg: &ContextualRouterConfig,
) -> Result<MoDEGate> {
    let hidden_dim = w_b.len();
    let norm = w_b.iter().map(|&v| v * v).sum::<f64>().sqrt();
    let gate = if !norm.is_finite() || norm < 1e-10 {
        let mut rk = vec![0.0f32; hidden_dim];
        rk[0] = 1.0;
        MoDEGate::Contextual {
            router_key: rk,
            temperature: cfg.max_temperature.clamp(1e-4, 10.0) as f32,
            bias: bias_b.clamp(-20.0, 20.0) as f32,
            gain: cfg.gain,
        }
    } else {
        let mut rk: Vec<f32> = w_b.iter().map(|&v| (v / norm) as f32).collect();
        // Re-normalize in f32 so ||router_key||_2 == 1.0 to single-precision accuracy.
        let rk_norm = rk
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            .sqrt();
        if rk_norm > 1e-12 {
            for v in &mut rk {
                *v = (f64::from(*v) / rk_norm) as f32;
            }
        }
        let temp = (1.0 / norm).clamp(cfg.min_temperature.max(1e-4), cfg.max_temperature) as f32;
        MoDEGate::Contextual {
            router_key: rk,
            temperature: temp,
            bias: bias_b as f32,
            gain: cfg.gain,
        }
    };
    gate.validate()?;
    Ok(gate)
}

/// Train discriminative per-bank [`MoDEGate::Contextual`] parameters across `num_banks` domain
/// banks using exact first-order L2-regularized binary cross-entropy + margin-contrastive Adam.
///
/// Each returned gate `gates[b]` has unit-norm `router_key`, calibrated `temperature`, and `bias`
/// that plug directly into [`MoDEGate::Contextual::evaluate`] with full `.hmem` wire compatibility.
pub fn train_contextual_router(
    num_banks: usize,
    hidden_dim: usize,
    samples: &[RouterSample],
    config: &ContextualRouterConfig,
) -> Result<ContextualRouterReport> {
    if num_banks == 0 {
        bail!("train_contextual_router: num_banks must be > 0");
    }
    if hidden_dim == 0 {
        bail!("train_contextual_router: hidden_dim must be > 0");
    }
    if samples.is_empty() {
        bail!("train_contextual_router: samples must be non-empty");
    }
    if !config.lr.is_finite() || config.lr <= 0.0 {
        bail!("train_contextual_router: lr must be finite and > 0");
    }
    if !config.min_temperature.is_finite()
        || !config.max_temperature.is_finite()
        || config.min_temperature <= 0.0
        || config.min_temperature > config.max_temperature
    {
        bail!("train_contextual_router: invalid temperature bounds");
    }
    if !config.gain.is_finite() {
        bail!("train_contextual_router: gain must be finite");
    }

    let mut features: Vec<Vec<f64>> = Vec::with_capacity(samples.len());
    let mut labels: Vec<Option<usize>> = Vec::with_capacity(samples.len());
    let mut pos_counts = vec![0usize; num_banks];
    let mut neg_controls = 0usize;

    for (i, s) in samples.iter().enumerate() {
        if s.hidden.len() != hidden_dim {
            bail!(
                "train_contextual_router: sample {i} hidden len {} != hidden_dim {hidden_dim}",
                s.hidden.len()
            );
        }
        if s.hidden.iter().any(|v| !v.is_finite()) {
            bail!("train_contextual_router: sample {i} contains non-finite value");
        }
        if let Some(b) = s.bank_idx {
            if b >= num_banks {
                bail!("train_contextual_router: sample {i} bank_idx {b} >= num_banks {num_banks}");
            }
            pos_counts[b] += 1;
        } else {
            neg_controls += 1;
        }
        features.push(normalize_hidden_exact(&s.hidden, hidden_dim));
        labels.push(s.bank_idx);
    }

    // Degenerate single-bank case with zero negative/control samples: construct a clean
    // unit-norm centroid gate calibrated so in-domain vectors activate >= 0.95 and orthogonal
    // prompts stay closed.
    if num_banks == 1 && neg_controls == 0 {
        let mut mu = vec![0.0f64; hidden_dim];
        for x in &features {
            for j in 0..hidden_dim {
                mu[j] += x[j] / (features.len() as f64);
            }
        }
        let mu_norm = mu.iter().map(|&v| v * v).sum::<f64>().sqrt();
        let mut w0 = vec![0.0f64; hidden_dim];
        let mut c_in = 0.0f64;
        if mu_norm > 1e-12 {
            for j in 0..hidden_dim {
                w0[j] = mu[j] / mu_norm;
            }
            for x in &features {
                let dot: f64 = x.iter().zip(&w0).map(|(a, b)| a * b).sum();
                c_in += dot / (features.len() as f64);
            }
        } else {
            w0[0] = 1.0;
            c_in = 1.0;
        }
        let temp = (c_in.max(0.05) / 7.0).clamp(config.min_temperature, config.max_temperature);
        let scale = 1.0 / temp;
        for v in &mut w0 {
            *v *= scale;
        }
        let bias0 = -(0.5 * c_in) / temp;
        let gate = pack_contextual_gate(&w0, bias0, config)?;
        let gates = vec![gate];
        let train_metrics = evaluate_contextual_router(&gates, samples);
        return Ok(ContextualRouterReport {
            gates,
            steps_run: 0,
            initial_loss: 0.0,
            final_loss: 0.0,
            train_metrics,
        });
    }

    let mut rng = SplitMix64::new(config.seed);

    // Deterministic warm-start from normalized class centroids (+ tiny seeded jitter) for rapid
    // convergence on both tight real-world transformer hidden states and synthetic clusters.
    let mut w = vec![vec![0.0f64; hidden_dim]; num_banks];
    let mut bias = vec![0.0f64; num_banks];
    for b in 0..num_banks {
        if pos_counts[b] == 0 {
            bias[b] = -6.0;
            continue;
        }
        let mut mu_pos = vec![0.0f64; hidden_dim];
        let mut mu_neg = vec![0.0f64; hidden_dim];
        let mut n_neg = 0usize;
        for (x, &y) in features.iter().zip(&labels) {
            if y == Some(b) {
                for j in 0..hidden_dim {
                    mu_pos[j] += x[j] / (pos_counts[b] as f64);
                }
            } else {
                n_neg += 1;
                for j in 0..hidden_dim {
                    mu_neg[j] += x[j];
                }
            }
        }
        if n_neg > 0 {
            for v in &mut mu_neg {
                *v /= n_neg as f64;
            }
        }
        let mut diff = vec![0.0f64; hidden_dim];
        let mut sq = 0.0f64;
        for j in 0..hidden_dim {
            let d_j = (mu_pos[j] - mu_neg[j]) + 1e-4 * rng.next_signed_unit();
            diff[j] = d_j;
            sq += d_j * d_j;
        }
        let nrm = sq.sqrt();
        if nrm > 1e-12 {
            for j in 0..hidden_dim {
                w[b][j] = diff[j] / nrm;
            }
        }
    }

    let all_indices: Vec<usize> = (0..samples.len()).collect();
    let mut perm = all_indices.clone();
    let use_minibatch = config
        .batch_size
        .is_some_and(|bs| bs > 0 && bs < samples.len());
    let batch_size = config.batch_size.unwrap_or(samples.len()).max(1);

    let mut grad_w = vec![vec![0.0f64; hidden_dim]; num_banks];
    let mut grad_b = vec![0.0f64; num_banks];
    let mut m_w = vec![vec![0.0f64; hidden_dim]; num_banks];
    let mut v_w = vec![vec![0.0f64; hidden_dim]; num_banks];
    let mut m_b = vec![0.0f64; num_banks];
    let mut v_b = vec![0.0f64; num_banks];

    let initial_loss = loss_and_grad_batch(
        num_banks,
        hidden_dim,
        &features,
        &labels,
        &all_indices,
        &w,
        &bias,
        config,
        &mut grad_w,
        &mut grad_b,
    );

    let max_w_norm = 1.0 / config.min_temperature.max(1e-4);
    let mut steps_run = 0usize;
    let mut cursor = 0usize;

    for step in 1..=config.max_steps {
        let batch: &[usize] = if use_minibatch {
            if cursor == 0 || cursor >= perm.len() {
                rng.shuffle(&mut perm);
                cursor = 0;
            }
            let end = (cursor + batch_size).min(perm.len());
            let slice = &perm[cursor..end];
            cursor = end;
            slice
        } else {
            &all_indices
        };

        let _step_loss = loss_and_grad_batch(
            num_banks,
            hidden_dim,
            &features,
            &labels,
            batch,
            &w,
            &bias,
            config,
            &mut grad_w,
            &mut grad_b,
        );
        steps_run = step;

        let frac = ((step - 1) as f64) / (config.max_steps.max(1) as f64);
        let lr_t = config.lr * (0.1 + 0.9 * 0.5 * (1.0 + (std::f64::consts::PI * frac).cos()));
        let bc1 = 1.0 - config.beta1.powi(step as i32);
        let bc2 = 1.0 - config.beta2.powi(step as i32);

        let mut max_grad_inf = 0.0f64;
        for b in 0..num_banks {
            let gb = grad_b[b];
            max_grad_inf = max_grad_inf.max(gb.abs());
            m_b[b] = config.beta1 * m_b[b] + (1.0 - config.beta1) * gb;
            v_b[b] = config.beta2 * v_b[b] + (1.0 - config.beta2) * gb * gb;
            bias[b] -= lr_t * (m_b[b] / bc1) / ((v_b[b] / bc2).sqrt() + config.eps);

            let wb = &mut w[b];
            let gwb = &grad_w[b];
            let mwb = &mut m_w[b];
            let vwb = &mut v_w[b];
            let mut sq = 0.0f64;
            for j in 0..hidden_dim {
                let g = gwb[j];
                max_grad_inf = max_grad_inf.max(g.abs());
                mwb[j] = config.beta1 * mwb[j] + (1.0 - config.beta1) * g;
                vwb[j] = config.beta2 * vwb[j] + (1.0 - config.beta2) * g * g;
                wb[j] -= lr_t * (mwb[j] / bc1) / ((vwb[j] / bc2).sqrt() + config.eps);
                sq += wb[j] * wb[j];
            }
            // Enforce temperature >= min_temperature inside optimization so bias stays jointly optimal.
            let nrm = sq.sqrt();
            if nrm > max_w_norm {
                let s = max_w_norm / nrm;
                for v in wb.iter_mut() {
                    *v *= s;
                }
            }
        }

        if !use_minibatch && step >= 20 && max_grad_inf < 1e-6 {
            break;
        }
    }

    let final_loss = loss_and_grad_batch(
        num_banks,
        hidden_dim,
        &features,
        &labels,
        &all_indices,
        &w,
        &bias,
        config,
        &mut grad_w,
        &mut grad_b,
    );

    let mut gates = Vec::with_capacity(num_banks);
    for b in 0..num_banks {
        gates.push(pack_contextual_gate(&w[b], bias[b], config)?);
    }
    let train_metrics = evaluate_contextual_router(&gates, samples);
    Ok(ContextualRouterReport {
        gates,
        steps_run,
        initial_loss,
        final_loss,
        train_metrics,
    })
}

/// Evaluate a slice of trained [`MoDEGate`]s against labeled samples using exact
/// [`MoDEGate::evaluate`] runtime semantics.
pub fn evaluate_contextual_router(
    gates: &[MoDEGate],
    samples: &[RouterSample],
) -> RouterEvalMetrics {
    let mut top1_correct = 0usize;
    let mut top1_total = 0usize;
    let mut in_sum = 0.0f64;
    let mut in_cnt = 0usize;
    let mut min_in = f64::INFINITY;
    let mut peer_sum = 0.0f64;
    let mut peer_cnt = 0usize;
    let mut ctrl_sum = 0.0f64;
    let mut ctrl_cnt = 0usize;
    let mut max_ctrl = 0.0f64;

    for s in samples {
        let scores: Vec<f64> = gates
            .iter()
            .map(|g| f64::from(g.evaluate(Some(&s.hidden))))
            .collect();
        match s.bank_idx {
            Some(target) if target < gates.len() => {
                top1_total += 1;
                let mut best_idx = 0usize;
                let mut best_val = f64::NEG_INFINITY;
                for (idx, &sc) in scores.iter().enumerate() {
                    if sc > best_val {
                        best_val = sc;
                        best_idx = idx;
                    }
                }
                if best_idx == target {
                    top1_correct += 1;
                }
                for (idx, &sc) in scores.iter().enumerate() {
                    if idx == target {
                        in_sum += sc;
                        in_cnt += 1;
                        if sc < min_in {
                            min_in = sc;
                        }
                    } else {
                        peer_sum += sc;
                        peer_cnt += 1;
                    }
                }
            }
            _ => {
                for &sc in &scores {
                    ctrl_sum += sc;
                    ctrl_cnt += 1;
                    if sc > max_ctrl {
                        max_ctrl = sc;
                    }
                }
            }
        }
    }

    RouterEvalMetrics {
        top1_accuracy: if top1_total > 0 {
            top1_correct as f64 / top1_total as f64
        } else {
            0.0
        },
        top1_correct,
        top1_total,
        mean_in_domain_activation: if in_cnt > 0 {
            in_sum / in_cnt as f64
        } else {
            0.0
        },
        min_in_domain_activation: if in_cnt > 0 { min_in } else { 0.0 },
        mean_peer_domain_activation: if peer_cnt > 0 {
            peer_sum / peer_cnt as f64
        } else {
            0.0
        },
        mean_control_activation: if ctrl_cnt > 0 {
            ctrl_sum / ctrl_cnt as f64
        } else {
            0.0
        },
        max_control_activation: max_ctrl,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_cluster_vector(
        rng: &mut SplitMix64,
        center: &[f32],
        noise_scale: f32,
        shared_prefix: &[f32],
    ) -> Vec<f32> {
        center
            .iter()
            .zip(shared_prefix)
            .map(|(&c, &sp)| sp + c + noise_scale * (rng.next_signed_unit() as f32))
            .collect()
    }

    #[test]
    fn analytic_gradient_matches_central_finite_differences() {
        let num_banks = 3;
        let d = 8;
        let mut rng = SplitMix64::new(42);
        let mut samples = Vec::new();
        for b in 0..num_banks {
            for _ in 0..3 {
                let h: Vec<f32> = (0..d).map(|_| rng.next_signed_unit() as f32).collect();
                samples.push(RouterSample {
                    bank_idx: Some(b),
                    hidden: h,
                });
            }
        }
        for _ in 0..2 {
            let h: Vec<f32> = (0..d).map(|_| rng.next_signed_unit() as f32).collect();
            samples.push(RouterSample {
                bank_idx: None,
                hidden: h,
            });
        }
        let features: Vec<Vec<f64>> = samples
            .iter()
            .map(|s| normalize_hidden_exact(&s.hidden, d))
            .collect();
        let labels: Vec<Option<usize>> = samples.iter().map(|s| s.bank_idx).collect();
        let batch: Vec<usize> = (0..samples.len()).collect();

        let mut w: Vec<Vec<f64>> = (0..num_banks)
            .map(|_| (0..d).map(|_| 0.5 * rng.next_signed_unit()).collect())
            .collect();
        let mut bias: Vec<f64> = (0..num_banks)
            .map(|_| 0.5 * rng.next_signed_unit())
            .collect();
        let cfg = ContextualRouterConfig {
            l2_reg: 1e-2,
            margin_weight: 0.7,
            pair_margin_weight: 0.6,
            ..Default::default()
        };
        let mut gw = vec![vec![0.0; d]; num_banks];
        let mut gb = vec![0.0; num_banks];
        let _ = loss_and_grad_batch(
            num_banks, d, &features, &labels, &batch, &w, &bias, &cfg, &mut gw, &mut gb,
        );

        let eps = 1e-6;
        let mut tmp_gw = vec![vec![0.0; d]; num_banks];
        let mut tmp_gb = vec![0.0; num_banks];
        for b in 0..num_banks {
            let orig = bias[b];
            bias[b] = orig + eps;
            let lp = loss_and_grad_batch(
                num_banks,
                d,
                &features,
                &labels,
                &batch,
                &w,
                &bias,
                &cfg,
                &mut tmp_gw,
                &mut tmp_gb,
            );
            bias[b] = orig - eps;
            let lm = loss_and_grad_batch(
                num_banks,
                d,
                &features,
                &labels,
                &batch,
                &w,
                &bias,
                &cfg,
                &mut tmp_gw,
                &mut tmp_gb,
            );
            bias[b] = orig;
            let fd = (lp - lm) / (2.0 * eps);
            assert!(
                (fd - gb[b]).abs() < 1e-5,
                "bias[{b}] grad mismatch: analytic={} fd={}",
                gb[b],
                fd
            );
            for j in 0..d {
                let ow = w[b][j];
                w[b][j] = ow + eps;
                let lp = loss_and_grad_batch(
                    num_banks,
                    d,
                    &features,
                    &labels,
                    &batch,
                    &w,
                    &bias,
                    &cfg,
                    &mut tmp_gw,
                    &mut tmp_gb,
                );
                w[b][j] = ow - eps;
                let lm = loss_and_grad_batch(
                    num_banks,
                    d,
                    &features,
                    &labels,
                    &batch,
                    &w,
                    &bias,
                    &cfg,
                    &mut tmp_gw,
                    &mut tmp_gb,
                );
                w[b][j] = ow;
                let fd = (lp - lm) / (2.0 * eps);
                assert!(
                    (fd - gw[b][j]).abs() < 1e-5,
                    "w[{b}][{j}] grad mismatch: analytic={} fd={}",
                    gw[b][j],
                    fd
                );
            }
        }
    }

    #[test]
    fn learned_mode_router_4_domain_3_distractor_and_neutral_controls() -> Result<()> {
        // 4 real domain banks + 3 distractor banks (all 7 mounted in the router) + neutral controls.
        // Includes a strong shared chat-template prefix component (realistic for Zen 7 Layer-0/1
        // hidden states!) so naive cosine centroids struggle while the learned router cleanly
        // separates every bank and suppresses all off-domain & neutral control activations.
        let num_domain = 4usize;
        let num_distractor = 3usize;
        let num_banks = num_domain + num_distractor;
        let hidden_dim = 128usize;
        let mut rng = SplitMix64::new(0x2026_0707);

        let shared_prefix: Vec<f32> = (0..hidden_dim)
            .map(|_| 1.5 * (rng.next_signed_unit() as f32))
            .collect();
        let centers: Vec<Vec<f32>> = (0..num_banks)
            .map(|_| {
                (0..hidden_dim)
                    .map(|_| 0.45 * (rng.next_signed_unit() as f32))
                    .collect()
            })
            .collect();
        let control_center: Vec<f32> = (0..hidden_dim)
            .map(|_| 0.35 * (rng.next_signed_unit() as f32))
            .collect();

        let mut train_samples = Vec::new();
        let mut test_samples = Vec::new();
        for b in 0..num_banks {
            for _ in 0..24 {
                train_samples.push(RouterSample {
                    bank_idx: Some(b),
                    hidden: make_cluster_vector(&mut rng, &centers[b], 0.12, &shared_prefix),
                });
            }
            for _ in 0..25 {
                test_samples.push(RouterSample {
                    bank_idx: Some(b),
                    hidden: make_cluster_vector(&mut rng, &centers[b], 0.12, &shared_prefix),
                });
            }
        }
        // Neutral/control prompts (bank_idx = None)
        for _ in 0..32 {
            train_samples.push(RouterSample {
                bank_idx: None,
                hidden: make_cluster_vector(&mut rng, &control_center, 0.25, &shared_prefix),
            });
        }
        for _ in 0..32 {
            test_samples.push(RouterSample {
                bank_idx: None,
                hidden: make_cluster_vector(&mut rng, &control_center, 0.25, &shared_prefix),
            });
        }

        let cfg = ContextualRouterConfig::default();
        let report = train_contextual_router(num_banks, hidden_dim, &train_samples, &cfg)?;
        assert_eq!(report.gates.len(), num_banks);
        assert!(
            report.final_loss < report.initial_loss,
            "loss did not decrease: {} -> {}",
            report.initial_loss,
            report.final_loss
        );

        // Verify unit-norm router_key and valid MoDEGate wire parameters on every trained gate.
        for (b, gate) in report.gates.iter().enumerate() {
            gate.validate()?;
            match gate {
                MoDEGate::Contextual {
                    router_key,
                    temperature,
                    bias,
                    gain,
                } => {
                    let norm: f32 = router_key.iter().map(|x| x * x).sum::<f32>().sqrt();
                    assert!(
                        (norm - 1.0).abs() < 1e-4,
                        "bank {b} router_key not unit norm: {norm}"
                    );
                    assert!(temperature.is_finite() && *temperature > 0.0);
                    assert!(bias.is_finite());
                    assert!((*gain - 1.0).abs() < 1e-6);
                }
                _ => panic!("expected Contextual gate for bank {b}"),
            }
        }

        // Verify determinism: identical inputs + seed produce bit-exact identical gates.
        let report2 = train_contextual_router(num_banks, hidden_dim, &train_samples, &cfg)?;
        assert_eq!(
            report.gates, report2.gates,
            "router training must be bit-exact deterministic"
        );

        // Evaluate on unseen held-out test vectors (4 domain banks + 3 distractor banks + controls).
        let eval_all = evaluate_contextual_router(&report.gates, &test_samples);
        // Domain-only slice (4 real domain banks vs 3 distractor banks + controls)
        let domain_test: Vec<RouterSample> = test_samples
            .iter()
            .filter(|s| s.bank_idx.is_none_or(|b| b < num_domain))
            .cloned()
            .collect();
        let eval_dom = evaluate_contextual_router(&report.gates, &domain_test);

        assert!(
            eval_all.top1_accuracy >= 0.98,
            "held-out 7-bank top-1 accuracy {:.3} < 0.98",
            eval_all.top1_accuracy
        );
        assert!(
            eval_dom.top1_accuracy >= 0.98,
            "held-out 4-domain top-1 accuracy {:.3} < 0.98",
            eval_dom.top1_accuracy
        );
        assert!(
            eval_all.mean_in_domain_activation > 0.92,
            "mean in-domain activation {:.4} <= 0.92",
            eval_all.mean_in_domain_activation
        );
        assert!(
            eval_all.mean_peer_domain_activation < 0.05,
            "mean peer-domain activation {:.4} >= 0.05",
            eval_all.mean_peer_domain_activation
        );
        assert!(
            eval_all.mean_control_activation < 0.05,
            "mean control activation {:.4} >= 0.05",
            eval_all.mean_control_activation
        );
        Ok(())
    }

    #[test]
    fn trained_router_suppresses_distractor_banks_under_topk_pruning() -> Result<()> {
        use crate::memory::{MemoryBank, RequestMemoryScope, RowQuant, SparseMemoryOverlay};
        use hanzo_ml::Device;

        let num_domain = 4usize;
        let num_distractor = 3usize;
        let num_banks = num_domain + num_distractor;
        let hidden_dim = 64usize;
        let mut rng = SplitMix64::new(0xBEEF_CAFE);

        let shared: Vec<f32> = (0..hidden_dim)
            .map(|_| 1.0 * (rng.next_signed_unit() as f32))
            .collect();
        let centers: Vec<Vec<f32>> = (0..num_banks)
            .map(|_| {
                (0..hidden_dim)
                    .map(|_| 0.5 * (rng.next_signed_unit() as f32))
                    .collect()
            })
            .collect();

        let mut samples = Vec::new();
        for b in 0..num_banks {
            for _ in 0..16 {
                samples.push(RouterSample {
                    bank_idx: Some(b),
                    hidden: make_cluster_vector(&mut rng, &centers[b], 0.1, &shared),
                });
            }
        }
        let report = train_contextual_router(
            num_banks,
            hidden_dim,
            &samples,
            &ContextualRouterConfig::default(),
        )?;

        let overlay = SparseMemoryOverlay::new();
        overlay.set_top_k_banks(Some(1))?;
        for b in 0..num_banks {
            let id = if b < num_domain {
                format!("domain-{b}")
            } else {
                format!("distractor-{}", b - num_domain)
            };
            let mut bank = MemoryBank::new(
                id,
                "tenant/alpha",
                4,
                RowQuant::Int8,
                report.gates[b].clone(),
            );
            bank.insert_row(1, &[b as f32 + 1.0, 0.0, 0.0, 0.0])?;
            overlay.mount(bank)?;
        }

        let snap = overlay.snapshot()?;
        let scope = RequestMemoryScope::namespaces(["tenant/alpha"]);
        // On every unseen domain prompt, top_k=1 selects the exact matching domain bank and
        // prunes all 3 distractor banks + 3 peer domain banks on BOTH CPU and device paths!
        for d in 0..num_domain {
            let query = make_cluster_vector(&mut rng, &centers[d], 0.1, &shared);
            let sel_cpu = snap.select_banks(1, Some(4), &scope, Some(&query), hidden_dim);
            assert_eq!(sel_cpu.per_token[0].len(), 1);
            let picked_id = &snap.banks[sel_cpu.per_token[0][0].0].bank_id;
            assert_eq!(picked_id, &format!("domain-{d}"));
            assert!(sel_cpu.per_token[0][0].1 > 0.92);

            let h_t = hanzo_ml::Tensor::from_slice(&query, (1, 1, hidden_dim), &Device::Cpu)?;
            let sel_dev = snap.select_banks_from_device_hidden(Some(&h_t), 1, Some(4), &scope)?;
            assert_eq!(sel_dev.per_token[0].len(), 1);
            assert_eq!(sel_dev.per_token[0][0].0, sel_cpu.per_token[0][0].0);
            assert!((sel_dev.per_token[0][0].1 - sel_cpu.per_token[0][0].1).abs() < 1e-4);
        }
        Ok(())
    }
}
