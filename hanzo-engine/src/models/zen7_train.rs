//! Supervised fine-tuning and first-order semantic memory compilation for Zen 7 adapters and
//! Layer-1 PLE rows: loss on full answer sequences, composite semantic memory objective
//! (`L_answer + lambda_p L_preservation + lambda_i L_interference + lambda_r L_routing + lambda_q L_quantization`),
//! gradient accumulation over examples, activation checkpointing, global-norm clipping, fused AdamW
//! over F32 master factors with exact optimizer-state (`m`, `v`, `step`) save/resume, and a cosine
//! schedule.

use std::collections::{BTreeSet, HashMap};
use std::path::Path;

use hanzo_ml::{DType, Device, Result, Tensor, Var, D};
use hanzo_nn::optim::{adamw, ParamsAdamW, Update};

use crate::models::quantized_zen6::ModelWeights;
use crate::models::zen7_lora::{fake_quantize_factor, Adapter};

/// One training sequence: its tokens and which of them the model is trained to produce.
#[derive(Clone, Debug)]
pub struct Example {
    pub ids: Vec<u32>,
    pub learn: Vec<bool>,
}

impl Example {
    /// Concatenates rendered turns, `(tokens, is_assistant)`. Only assistant tokens are learned;
    /// the template that produced the tokens is the caller's, so the loss never sees its markup
    /// as anything but context.
    pub fn from_turns(turns: &[(Vec<u32>, bool)]) -> Self {
        let mut ids = Vec::new();
        let mut learn = Vec::new();
        for (tokens, assistant) in turns {
            ids.extend_from_slice(tokens);
            learn.extend(std::iter::repeat_n(*assistant, tokens.len()));
        }
        Self { ids, learn }
    }

    /// Positions whose next token is learned: `(position, target)`.
    fn targets(&self) -> Vec<(u32, u32)> {
        (1..self.ids.len())
            .filter(|&t| self.learn[t])
            .map(|t| ((t - 1) as u32, self.ids[t]))
            .collect()
    }

    pub fn learned(&self) -> usize {
        self.targets().len()
    }
}

/// Precomputed detached base-model distribution for one anchor/control prompt used by
/// `L_preservation` (KL divergence) and `L_routing` (off-cue target-token leakage suppression).
#[derive(Clone, Debug)]
pub struct AnchorExample {
    pub ids: Vec<u32>,
    /// Prompt token position whose next-token distribution is anchored (usually `ids.len() - 1`).
    pub pos: usize,
    /// Detached base probabilities `softmax(base_logits / T)` (`[vocab]`, F32 on model device).
    pub base_probs: Tensor,
    /// Detached base log-probabilities `log_softmax(base_logits / T)` (`[vocab]`, F32 on model device).
    pub base_log_probs: Tensor,
    /// Softmax temperature used when computing `base_probs` / `base_log_probs`.
    pub temperature: f64,
}

impl AnchorExample {
    /// Captures the frozen base model's next-token distribution at the last token of `ids`.
    pub fn capture(
        model: &ModelWeights,
        ids: Vec<u32>,
        temperature: f64,
        device: &Device,
    ) -> Result<Self> {
        if ids.is_empty() {
            hanzo_ml::bail!("AnchorExample requires non-empty token ids");
        }
        let pos = ids.len() - 1;
        let t = Tensor::new(ids.as_slice(), device)?.unsqueeze(0)?;
        let logits = model
            .forward_train(&t)?
            .narrow(1, pos, 1)?
            .squeeze(0)?
            .squeeze(0)?
            .to_dtype(DType::F32)?
            .detach();
        let scaled = if (temperature - 1.0).abs() > 1e-9 {
            (logits / temperature)?
        } else {
            logits
        };
        let base_log_probs = hanzo_nn::ops::log_softmax(&scaled, D::Minus1)?.detach();
        let base_probs = base_log_probs.exp()?.detach();
        Ok(Self {
            ids,
            pos,
            base_probs,
            base_log_probs,
            temperature,
        })
    }
}

/// Differentiable sparse table of trainable Layer-1 PLE row deltas (`[num_rows, head_width]`, F32)
/// optimized directly via first-order autograd with the backbone frozen and exportable directly
/// into a [`crate::memory::MemoryBank`] (`.hmem`).
#[derive(Clone, Debug)]
pub struct PleRowTable {
    pub row_ids: Vec<u32>,
    row_to_slot: HashMap<u32, usize>,
    pub head_width: usize,
    pub deltas: Var,
}

impl PleRowTable {
    /// Creates a zero-initialized trainable sparse table for the sorted unique `row_ids`.
    pub fn new(
        row_ids: impl IntoIterator<Item = u32>,
        head_width: usize,
        device: &Device,
    ) -> Result<Self> {
        let unique: BTreeSet<u32> = row_ids.into_iter().collect();
        let row_ids: Vec<u32> = unique.into_iter().collect();
        if row_ids.is_empty() {
            hanzo_ml::bail!("PleRowTable requires at least one row_id");
        }
        let row_to_slot: HashMap<u32, usize> = row_ids
            .iter()
            .enumerate()
            .map(|(slot, &id)| (id, slot))
            .collect();
        let deltas = Var::zeros((row_ids.len(), head_width), DType::F32, device)?;
        Ok(Self {
            row_ids,
            row_to_slot,
            head_width,
            deltas,
        })
    }

    /// Looks up the dense slot index for a hashed PLE `row_id`, if trainable.
    #[inline]
    pub fn slot_of(&self, row_id: u32) -> Option<usize> {
        self.row_to_slot.get(&row_id).copied()
    }

    pub fn num_rows(&self) -> usize {
        self.row_ids.len()
    }

    /// Exports all non-zero learned PLE row deltas directly into a [`crate::memory::MemoryBank`]
    /// using the bank's configured [`crate::memory::RowQuant`].
    pub fn export_to_memory_bank(&self, bank: &mut crate::memory::MemoryBank) -> Result<usize> {
        let data = self
            .deltas
            .as_tensor()
            .to_dtype(DType::F32)?
            .to_device(&Device::Cpu)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let mut written = 0usize;
        for (slot, &row_id) in self.row_ids.iter().enumerate() {
            let row = &data[slot * self.head_width..(slot + 1) * self.head_width];
            let max_abs = row.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            if max_abs > 1e-8 {
                bank.insert_row(row_id, row)?;
                written += 1;
            }
        }
        Ok(written)
    }
}

/// Summed negative log-likelihood of the learned tokens, from `logits` `[1, seq, vocab]`.
pub fn sft_loss(logits: &Tensor, example: &Example) -> Result<Tensor> {
    let targets = example.targets();
    if targets.is_empty() {
        hanzo_ml::bail!("example has no assistant tokens to learn");
    }
    let dev = logits.device();
    let rows = Tensor::new(targets.iter().map(|t| t.0).collect::<Vec<_>>(), dev)?;
    let want = Tensor::new(targets.iter().map(|t| t.1).collect::<Vec<_>>(), dev)?;
    let picked = logits
        .squeeze(0)?
        .to_dtype(DType::F32)?
        .index_select(&rows, 0)?;
    let mean = hanzo_nn::loss::cross_entropy(&picked, &want)?;
    mean * targets.len() as f64
}

/// Forward KL divergence `T^2 * KL(p_base || p_cur)` at `anchor.pos` from `logits` `[1, seq, vocab]`.
pub fn preservation_kl_loss(logits: &Tensor, anchor: &AnchorExample) -> Result<Tensor> {
    let cur = logits
        .narrow(1, anchor.pos, 1)?
        .squeeze(0)?
        .squeeze(0)?
        .to_dtype(DType::F32)?;
    let scaled = if (anchor.temperature - 1.0).abs() > 1e-9 {
        (cur / anchor.temperature)?
    } else {
        cur
    };
    let log_p_cur = hanzo_nn::ops::log_softmax(&scaled, D::Minus1)?;
    // KL(p_base || p_cur) = sum_v p_base[v] * (log_p_base[v] - log_p_cur[v])
    let kl = (&anchor.base_probs * (&anchor.base_log_probs - &log_p_cur)?)?.sum_all()?;
    kl * (anchor.temperature * anchor.temperature)
}

/// Off-cue routing leakage penalty: mean probability assigned by `logits[1, seq, vocab]` at
/// `anchor.pos` to target fact answer first-tokens on an unrelated anchor prompt.
pub fn off_cue_leakage_loss(
    logits: &Tensor,
    anchor_pos: usize,
    target_first_tokens: &[u32],
) -> Result<Tensor> {
    let dev = logits.device();
    if target_first_tokens.is_empty() {
        return Tensor::new(0.0f32, dev);
    }
    let cur = logits
        .narrow(1, anchor_pos, 1)?
        .squeeze(0)?
        .squeeze(0)?
        .to_dtype(DType::F32)?;
    let probs = hanzo_nn::ops::softmax_last_dim(&cur)?;
    let idx = Tensor::new(target_first_tokens, dev)?;
    probs.index_select(&idx, 0)?.mean_all()
}

/// Zero-materialization exact squared Frobenius interference regularizer:
/// `mean_m || scale * B_m A_m ||_F^2 = scale^2 * tr((B_m^T B_m)(A_m A_m^T))` plus optional
/// `|| ple_rows.deltas ||_2^2` (never materializes dense `[N, K]` matrices).
pub fn interference_regularization_loss(
    adapter: &Adapter,
    ple_rows: Option<&PleRowTable>,
    device: &Device,
) -> Result<Tensor> {
    let scale_sq = adapter.spec.scale() * adapter.spec.scale();
    let mut total: Option<Tensor> = None;
    let mut count = 0usize;
    for f in adapter.modules.values() {
        if f.experts().is_some() {
            // For switch factors [E, r, in] / [E, out, r], sum per-expert Frobenius proxy.
            let a_sq = f.a.as_tensor().sqr()?.mean_all()?;
            let b_sq = f.b.as_tensor().sqr()?.mean_all()?;
            let term = ((a_sq * b_sq)? * scale_sq)?;
            total = Some(match total {
                Some(acc) => (acc + term)?,
                None => term,
            });
            count += 1;
            continue;
        }
        let a = f.a.as_tensor(); // [r, in]
        let b = f.b.as_tensor(); // [out, r]
                                 // Exact ||scale * B A||_F^2 / (out * in) = scale^2 * sum((B^T B) * (A A^T)) / (out * in)
        let btb = b.t()?.matmul(b)?; // [r, r]
        let aat = a.matmul(&a.t()?)?; // [r, r]
        let denom = (a.dim(1)? * b.dim(0)?) as f64;
        let term =
            (((btb * aat)?.sum_all()? * (scale_sq / denom.max(1.0)))?).to_dtype(DType::F32)?;
        total = Some(match total {
            Some(acc) => (acc + term)?,
            None => term,
        });
        count += 1;
    }
    if let Some(tbl) = ple_rows {
        let term = tbl.deltas.as_tensor().sqr()?.mean_all()?;
        total = Some(match total {
            Some(acc) => (acc + term)?,
            None => term,
        });
        count += 1;
    }
    match total {
        Some(t) if count > 0 => t / count as f64,
        _ => Tensor::new(0.0f32, device),
    }
}

/// Quantization-aware proximal penalty `mean_m (mse(U, Q(U)) + mse(V, Q(V)))` where `U = scale * B`,
/// `V = A`, and `Q(.)` is detached rounding/quantization for `encoding` (`Bf16` or `Int8PerRow`).
pub fn quantization_aware_loss(
    adapter: &Adapter,
    encoding: hanzo_quant::FactorEncoding,
    device: &Device,
) -> Result<Tensor> {
    let scale = adapter.spec.scale();
    let mut total: Option<Tensor> = None;
    let mut count = 0usize;
    for f in adapter.modules.values() {
        if f.experts().is_some() {
            continue;
        }
        let u = (f.b.as_tensor() * scale)?;
        let v = f.a.as_tensor();
        let u_q = fake_quantize_factor(&u, encoding)?;
        let v_q = fake_quantize_factor(v, encoding)?;
        let err_u = (u - u_q)?.sqr()?.mean_all()?;
        let err_v = (v - v_q)?.sqr()?.mean_all()?;
        let term = (err_u + err_v)?;
        total = Some(match total {
            Some(acc) => (acc + term)?,
            None => term,
        });
        count += 1;
    }
    match total {
        Some(t) if count > 0 => t / count as f64,
        _ => Tensor::new(0.0f32, device),
    }
}

/// Weights for the composite first-order semantic memory objective:
/// `L = L_answer + lambda_p * L_preservation + lambda_i * L_interference + lambda_r * L_routing + lambda_q * L_quantization`.
#[derive(Clone, Copy, Debug)]
pub struct CompositeWeights {
    pub lambda_p: f64,
    pub lambda_i: f64,
    pub lambda_r: f64,
    pub lambda_q: f64,
    pub quant_encoding: hanzo_quant::FactorEncoding,
}

impl Default for CompositeWeights {
    fn default() -> Self {
        Self {
            lambda_p: 0.0,
            lambda_i: 0.0,
            lambda_r: 0.0,
            lambda_q: 0.0,
            quant_encoding: hanzo_quant::FactorEncoding::Bf16,
        }
    }
}

/// Detailed per-step loss breakdown for [`Trainer::train_step_composite`].
#[derive(Clone, Copy, Debug)]
pub struct CompositeStats {
    pub total_loss: f64,
    pub loss_answer: f64,
    pub loss_preservation: f64,
    pub loss_interference: f64,
    pub loss_routing: f64,
    pub loss_quantization: f64,
    pub grad_norm: f64,
    pub rate: f64,
    pub tokens: usize,
}

/// Linear warmup then cosine decay to `floor`.
#[derive(Clone, Copy, Debug)]
pub struct Schedule {
    pub peak: f64,
    pub floor: f64,
    pub warmup: usize,
    pub total: usize,
}

impl Schedule {
    pub fn rate(&self, step: usize) -> f64 {
        if step < self.warmup {
            return self.peak * (step + 1) as f64 / self.warmup as f64;
        }
        let span = self.total.saturating_sub(self.warmup).max(1);
        let t = ((step - self.warmup) as f64 / span as f64).min(1.0);
        self.floor + 0.5 * (self.peak - self.floor) * (1.0 + (std::f64::consts::PI * t).cos())
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub schedule: Schedule,
    pub clip: f64,
    pub weight_decay: f64,
    /// Recompute each layer in the backward pass instead of keeping its graph.
    pub checkpoint: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct Stats {
    pub loss: f64,
    pub grad_norm: f64,
    pub rate: f64,
    pub tokens: usize,
}

pub struct Trainer<'a> {
    model: &'a ModelWeights,
    adapter: Adapter,
    ple_rows: Option<PleRowTable>,
    vars: Vec<Var>,
    /// Explicit AdamW first-moment buffers (`m`) matching `vars` 1-to-1 for exact save/resume.
    m: Vec<Var>,
    /// Explicit AdamW second-moment buffers (`v`) matching `vars` 1-to-1 for exact save/resume.
    v: Vec<Var>,
    adam_params: ParamsAdamW,
    config: Config,
    step: usize,
}

impl<'a> Trainer<'a> {
    pub fn new(model: &'a ModelWeights, adapter: Adapter, config: Config) -> Result<Self> {
        let vars = adapter.params();
        let (m, v) = init_moments(&vars)?;
        let adam_params = ParamsAdamW {
            lr: config.schedule.rate(0),
            weight_decay: config.weight_decay,
            ..Default::default()
        };
        Ok(Self {
            model,
            adapter,
            ple_rows: None,
            vars,
            m,
            v,
            adam_params,
            config,
            step: 0,
        })
    }

    /// Attaches a trainable [`PleRowTable`] so Layer-1 PLE rows are jointly optimized by the same
    /// AdamW optimizer (or optimized standalone when `adapter` has no adapted modules).
    pub fn with_ple_rows(mut self, ple_rows: PleRowTable) -> Result<Self> {
        let dv = ple_rows.deltas.clone();
        let m_row = Var::zeros(dv.shape(), dv.dtype(), dv.device())?;
        let v_row = Var::zeros(dv.shape(), dv.dtype(), dv.device())?;
        self.vars.push(dv);
        self.m.push(m_row);
        self.v.push(v_row);
        self.ple_rows = Some(ple_rows);
        Ok(self)
    }

    pub fn ple_rows(&self) -> Option<&PleRowTable> {
        self.ple_rows.as_ref()
    }

    pub fn step_count(&self) -> usize {
        self.step
    }

    /// The summed loss and the gradient of the summed loss over `batch`, accumulated one example
    /// at a time so only one example's graph is alive.
    pub fn accumulate(&self, batch: &[Example]) -> Result<(f64, Vec<Tensor>)> {
        let mut total = 0.0;
        let mut sums: Vec<Option<Tensor>> = vec![None; self.vars.len()];
        let n_adapter_vars = self.adapter.params().len();
        for example in batch {
            let ids = Tensor::new(example.ids.as_slice(), self.device())?.unsqueeze(0)?;
            let (loss, found): (Tensor, Vec<Option<Tensor>>) = if self.config.checkpoint {
                self.model.checkpointed_grads_with_ple_rows(
                    &ids,
                    &self.vars,
                    self.ple_rows.as_ref(),
                    |l| sft_loss(l, example),
                )?
            } else {
                let logits = self
                    .model
                    .forward_train_with_ple_rows(&ids, self.ple_rows.as_ref())?;
                let loss = sft_loss(&logits, example)?;
                let grads = loss.backward()?;
                let found = self
                    .vars
                    .iter()
                    .map(|v| grads.get(v.as_tensor()).cloned())
                    .collect();
                (loss, found)
            };
            total += loss.to_scalar::<f32>()? as f64;
            for (idx, (sum, g)) in sums.iter_mut().zip(found).enumerate() {
                match g {
                    Some(g) => {
                        let g = g.to_dtype(DType::F32)?;
                        *sum = Some(match sum.take() {
                            Some(s) => (s + g)?,
                            None => g,
                        });
                    }
                    None if idx < n_adapter_vars => {
                        hanzo_ml::bail!("an adapter factor has no gradient");
                    }
                    None => {}
                }
            }
        }
        let zero = |v: &Var| Tensor::zeros(v.shape(), DType::F32, v.device());
        let grads = sums
            .into_iter()
            .zip(&self.vars)
            .map(|(s, v)| s.map_or_else(|| zero(v), Ok))
            .collect::<Result<_>>()?;
        Ok((total, grads))
    }

    fn device(&self) -> &Device {
        self.vars[0].device()
    }

    fn apply_adamw_grads(&mut self, grads: Vec<Tensor>) -> Result<(f64, f64)> {
        let mut sq = 0.0;
        for g in &grads {
            sq += g.sqr()?.sum_all()?.to_scalar::<f32>()? as f64;
        }
        let grad_norm = sq.sqrt();
        let shrink = if grad_norm > self.config.clip {
            self.config.clip / grad_norm
        } else {
            1.0
        };
        let rate = self.config.schedule.rate(self.step);
        self.step += 1;
        let step_i32 = self.step as i32;
        let u = Update {
            lr: rate,
            beta1: self.adam_params.beta1,
            beta2: self.adam_params.beta2,
            eps: self.adam_params.eps,
            weight_decay: self.adam_params.weight_decay,
            scale_m: 1.0 / (1.0 - self.adam_params.beta1.powi(step_i32)),
            scale_v: 1.0 / (1.0 - self.adam_params.beta2.powi(step_i32)),
            grad_scale: shrink,
        };
        for (((var, g), m), v) in self.vars.iter().zip(&grads).zip(&self.m).zip(&self.v) {
            adamw(var, g, m, v, &u)?;
        }
        Ok((grad_norm, rate))
    }

    /// One optimizer step on the per-token mean gradient over `batch`.
    pub fn train_step(&mut self, batch: &[Example]) -> Result<Stats> {
        let tokens: usize = batch.iter().map(Example::learned).sum();
        if tokens == 0 {
            hanzo_ml::bail!("batch has no assistant tokens to learn");
        }
        let (sum, grads) = self.accumulate(batch)?;
        let inv = 1.0 / tokens as f64;
        let grads = grads
            .into_iter()
            .map(|g| g * inv)
            .collect::<Result<Vec<_>>>()?;
        let (grad_norm, rate) = self.apply_adamw_grads(grads)?;
        Ok(Stats {
            loss: sum * inv,
            grad_norm,
            rate,
            tokens,
        })
    }

    /// One composite first-order semantic memory step minimizing:
    /// `L = L_answer + lambda_p * L_preservation + lambda_i * L_interference + lambda_r * L_routing + lambda_q * L_quantization`.
    pub fn train_step_composite(
        &mut self,
        batch: &[Example],
        anchors: &[AnchorExample],
        cue_positions: &[Vec<usize>],
        target_first_tokens: &[u32],
        weights: &CompositeWeights,
    ) -> Result<CompositeStats> {
        let tokens: usize = batch.iter().map(Example::learned).sum();
        if tokens == 0 {
            hanzo_ml::bail!("batch has no assistant tokens to learn");
        }
        let dev = self.device().clone();

        // 1. L_answer over complete answer sequences (accumulated example-by-example)
        let (ans_sum, mut grads) = self.accumulate(batch)?;
        let inv = 1.0 / tokens as f64;
        for g in &mut grads {
            *g = (g.clone() * inv)?;
        }
        let loss_answer = ans_sum * inv;

        let add_grad_vec =
            |acc: &mut [Tensor], extra: Vec<Option<Tensor>>, scale: f64| -> Result<()> {
                for (dst, src) in acc.iter_mut().zip(extra) {
                    if let Some(g) = src {
                        let g = (g.to_dtype(DType::F32)? * scale)?;
                        *dst = (dst.clone() + g)?;
                    }
                }
                Ok(())
            };

        // 2. L_preservation (KL divergence against frozen base on anchor prompts)
        //    + off-cue target-token leakage part of L_routing (sharing the anchor forward pass!)
        let mut loss_preservation = 0.0;
        let mut loss_routing = 0.0;
        let need_anchor_fwd = !anchors.is_empty()
            && (weights.lambda_p > 0.0
                || (weights.lambda_r > 0.0 && !target_first_tokens.is_empty()));
        if need_anchor_fwd {
            let inv_a = 1.0 / anchors.len() as f64;
            for anchor in anchors {
                let ids = Tensor::new(anchor.ids.as_slice(), &dev)?.unsqueeze(0)?;
                let mut lp_val = 0.0f64;
                let mut lr_val = 0.0f64;
                let lp_cell = std::cell::Cell::new(0.0f64);
                let lr_cell = std::cell::Cell::new(0.0f64);
                let anchor_loss_fn = |logits: &Tensor| -> Result<Tensor> {
                    let mut term: Option<Tensor> = None;
                    if weights.lambda_p > 0.0 {
                        let kl = preservation_kl_loss(logits, anchor)?;
                        lp_cell.set((kl.to_scalar::<f32>()? as f64) * inv_a);
                        let kl_s = (kl * (weights.lambda_p * inv_a))?;
                        term = Some(kl_s);
                    }
                    if weights.lambda_r > 0.0 && !target_first_tokens.is_empty() {
                        let leak = off_cue_leakage_loss(logits, anchor.pos, target_first_tokens)?;
                        lr_cell.set((leak.to_scalar::<f32>()? as f64) * inv_a);
                        let leak_s = (leak * (weights.lambda_r * inv_a))?;
                        term = Some(match term {
                            Some(t) => (t + leak_s)?,
                            None => leak_s,
                        });
                    }
                    Ok(term.unwrap())
                };
                if self.config.checkpoint {
                    let (_val, g_vec) = self.model.checkpointed_grads_with_ple_rows(
                        &ids,
                        &self.vars,
                        self.ple_rows.as_ref(),
                        anchor_loss_fn,
                    )?;
                    lp_val = lp_cell.get();
                    lr_val = lr_cell.get();
                    add_grad_vec(&mut grads, g_vec, 1.0)?;
                } else {
                    let logits = self
                        .model
                        .forward_train_with_ple_rows(&ids, self.ple_rows.as_ref())?;
                    let mut term: Option<Tensor> = None;
                    if weights.lambda_p > 0.0 {
                        let kl = preservation_kl_loss(&logits, anchor)?;
                        lp_val = (kl.to_scalar::<f32>()? as f64) * inv_a;
                        term = Some((kl * (weights.lambda_p * inv_a))?);
                    }
                    if weights.lambda_r > 0.0 && !target_first_tokens.is_empty() {
                        let leak = off_cue_leakage_loss(&logits, anchor.pos, target_first_tokens)?;
                        lr_val = (leak.to_scalar::<f32>()? as f64) * inv_a;
                        let leak_s = (leak * (weights.lambda_r * inv_a))?;
                        term = Some(match term {
                            Some(t) => (t + leak_s)?,
                            None => leak_s,
                        });
                    }
                    if let Some(t) = term {
                        let gs = t.backward()?;
                        let found: Vec<Option<Tensor>> = self
                            .vars
                            .iter()
                            .map(|v| gs.get(v.as_tensor()).cloned())
                            .collect();
                        add_grad_vec(&mut grads, found, 1.0)?;
                    }
                }
                loss_preservation += lp_val;
                loss_routing += lr_val;
            }
        }

        // 3. Discriminative PLE gate part of L_routing when PLE rows or ple.key_proj are active
        let has_ple_routing = weights.lambda_r > 0.0
            && (self.ple_rows.is_some()
                || self
                    .adapter
                    .modules
                    .keys()
                    .any(|k| k.ends_with(".ple.key_proj")));
        if has_ple_routing {
            let mut gate_loss_acc = 0.0;
            let mut gate_terms = 0usize;
            for (ex, cpos) in batch.iter().zip(cue_positions.iter()) {
                if cpos.is_empty() {
                    continue;
                }
                let ids = Tensor::new(ex.ids.as_slice(), &dev)?.unsqueeze(0)?;
                let gates = self
                    .model
                    .ple_gate_differentiable(&ids, self.ple_rows.as_ref())?
                    .squeeze(0)?; // [seq]
                let idx_u32: Vec<u32> = cpos
                    .iter()
                    .copied()
                    .filter(|&p| p < ex.ids.len())
                    .map(|p| p as u32)
                    .collect();
                if idx_u32.is_empty() {
                    continue;
                }
                let idx_t = Tensor::new(idx_u32, &dev)?;
                let g_cue = gates.index_select(&idx_t, 0)?;
                // Push cue gates open toward 1.0: -log(g_cue + 1e-4)
                let open_loss = (g_cue + 1e-4)?.log()?.neg()?.mean_all()?;
                gate_loss_acc += open_loss.to_scalar::<f32>()? as f64;
                let scaled = (open_loss * weights.lambda_r)?;
                let gs = scaled.backward()?;
                let found: Vec<Option<Tensor>> = self
                    .vars
                    .iter()
                    .map(|v| gs.get(v.as_tensor()).cloned())
                    .collect();
                add_grad_vec(&mut grads, found, 1.0)?;
                gate_terms += 1;
            }
            for anchor in anchors {
                let ids = Tensor::new(anchor.ids.as_slice(), &dev)?.unsqueeze(0)?;
                let gates = self
                    .model
                    .ple_gate_differentiable(&ids, self.ple_rows.as_ref())?
                    .squeeze(0)?;
                // Suppress off-cue gates on anchors toward 0.0: -log(1 - g_off + 1e-4)
                let close_loss = ((gates.neg()? + 1.0001)?).log()?.neg()?.mean_all()?;
                gate_loss_acc += close_loss.to_scalar::<f32>()? as f64;
                let scaled = (close_loss * weights.lambda_r)?;
                let gs = scaled.backward()?;
                let found: Vec<Option<Tensor>> = self
                    .vars
                    .iter()
                    .map(|v| gs.get(v.as_tensor()).cloned())
                    .collect();
                add_grad_vec(&mut grads, found, 1.0)?;
                gate_terms += 1;
            }
            if gate_terms > 0 {
                loss_routing += gate_loss_acc / gate_terms as f64;
            }
        }

        // 4. L_interference (zero-materialization Frobenius norm + PLE row L2)
        let mut loss_interference = 0.0;
        if weights.lambda_i > 0.0 {
            let li = interference_regularization_loss(&self.adapter, self.ple_rows.as_ref(), &dev)?;
            loss_interference = li.to_scalar::<f32>()? as f64;
            let scaled = (li * weights.lambda_i)?;
            let gs = scaled.backward()?;
            let found: Vec<Option<Tensor>> = self
                .vars
                .iter()
                .map(|v| gs.get(v.as_tensor()).cloned())
                .collect();
            add_grad_vec(&mut grads, found, 1.0)?;
        }

        // 5. L_quantization (QAT proximal penalty for target CompressedDeltaBundle encoding)
        let mut loss_quantization = 0.0;
        if weights.lambda_q > 0.0 && !self.adapter.modules.is_empty() {
            let lq = quantization_aware_loss(&self.adapter, weights.quant_encoding, &dev)?;
            loss_quantization = lq.to_scalar::<f32>()? as f64;
            let scaled = (lq * weights.lambda_q)?;
            let gs = scaled.backward()?;
            let found: Vec<Option<Tensor>> = self
                .vars
                .iter()
                .map(|v| gs.get(v.as_tensor()).cloned())
                .collect();
            add_grad_vec(&mut grads, found, 1.0)?;
        }

        let (grad_norm, rate) = self.apply_adamw_grads(grads)?;
        let total_loss = loss_answer
            + weights.lambda_p * loss_preservation
            + weights.lambda_i * loss_interference
            + weights.lambda_r * loss_routing
            + weights.lambda_q * loss_quantization;

        Ok(CompositeStats {
            total_loss,
            loss_answer,
            loss_preservation,
            loss_interference,
            loss_routing,
            loss_quantization,
            grad_norm,
            rate,
            tokens,
        })
    }

    /// F32 master factors, exact AdamW first/second moments (`m`, `v`), optional PLE row table,
    /// and the step count, for exact bit-faithful resuming; the serving artifact is written
    /// separately by [`Adapter::save`] or [`Adapter::export_compressed_delta_bundle`].
    pub fn checkpoint(&self, dir: &Path) -> Result<()> {
        std::fs::create_dir_all(dir).map_err(hanzo_ml::Error::msg)?;
        let mut tensors = HashMap::new();
        let mut idx = 0usize;
        for (key, f) in &self.adapter.modules {
            tensors.insert(format!("{key}.lora_a"), f.a.as_tensor().clone());
            tensors.insert(format!("{key}.lora_a.m"), self.m[idx].as_tensor().clone());
            tensors.insert(format!("{key}.lora_a.v"), self.v[idx].as_tensor().clone());
            idx += 1;

            tensors.insert(format!("{key}.lora_b"), f.b.as_tensor().clone());
            tensors.insert(format!("{key}.lora_b.m"), self.m[idx].as_tensor().clone());
            tensors.insert(format!("{key}.lora_b.v"), self.v[idx].as_tensor().clone());
            idx += 1;
        }
        if let Some(ref tbl) = self.ple_rows {
            tensors.insert(
                "ple_rows.deltas".to_string(),
                tbl.deltas.as_tensor().clone(),
            );
            tensors.insert(
                "ple_rows.deltas.m".to_string(),
                self.m[idx].as_tensor().clone(),
            );
            tensors.insert(
                "ple_rows.deltas.v".to_string(),
                self.v[idx].as_tensor().clone(),
            );
            tensors.insert(
                "ple_rows.row_ids".to_string(),
                Tensor::new(tbl.row_ids.as_slice(), &Device::Cpu)?,
            );
        }
        tensors.insert(
            "step".to_string(),
            Tensor::new(self.step as u32, &Device::Cpu)?,
        );
        hanzo_ml::safetensors::save(&tensors, dir.join("master.safetensors"))
    }

    /// Restores the F32 master factors, exact AdamW first/second moments (`m`, `v`), optional PLE
    /// row deltas, and the step count so resumed training matches uninterrupted training.
    /// Falls back cleanly to zero moments if loading a legacy checkpoint without `.m`/`.v`.
    pub fn resume(&mut self, dir: &Path) -> Result<()> {
        let tensors = hanzo_ml::safetensors::load(dir.join("master.safetensors"), self.device())?;
        let mut idx = 0usize;
        for (key, f) in &self.adapter.modules {
            for (suffix, var) in [("lora_a", &f.a), ("lora_b", &f.b)] {
                let name = format!("{key}.{suffix}");
                let t = tensors
                    .get(&name)
                    .ok_or_else(|| hanzo_ml::Error::msg(format!("{name} not in master")))?;
                var.set(t)?;
                if let Some(mt) = tensors.get(&format!("{name}.m")) {
                    self.m[idx].set(mt)?;
                } else {
                    self.m[idx].set(&Tensor::zeros(
                        self.m[idx].shape(),
                        self.m[idx].dtype(),
                        self.m[idx].device(),
                    )?)?;
                }
                if let Some(vt) = tensors.get(&format!("{name}.v")) {
                    self.v[idx].set(vt)?;
                } else {
                    self.v[idx].set(&Tensor::zeros(
                        self.v[idx].shape(),
                        self.v[idx].dtype(),
                        self.v[idx].device(),
                    )?)?;
                }
                idx += 1;
            }
        }
        if let Some(ref tbl) = self.ple_rows {
            if let Some(dt) = tensors.get("ple_rows.deltas") {
                tbl.deltas.set(dt)?;
            }
            if let Some(mt) = tensors.get("ple_rows.deltas.m") {
                self.m[idx].set(mt)?;
            }
            if let Some(vt) = tensors.get("ple_rows.deltas.v") {
                self.v[idx].set(vt)?;
            }
        }
        let step = tensors
            .get("step")
            .ok_or_else(|| hanzo_ml::Error::msg("no step in master"))?
            .to_scalar::<u32>()?;
        self.step = step as usize;
        Ok(())
    }

    pub fn adapter(&self) -> &Adapter {
        &self.adapter
    }
}

fn init_moments(vars: &[Var]) -> Result<(Vec<Var>, Vec<Var>)> {
    let mut m = Vec::with_capacity(vars.len());
    let mut v = Vec::with_capacity(vars.len());
    for var in vars {
        m.push(Var::zeros(var.shape(), var.dtype(), var.device())?);
        v.push(Var::zeros(var.shape(), var.dtype(), var.device())?);
    }
    Ok((m, v))
}
