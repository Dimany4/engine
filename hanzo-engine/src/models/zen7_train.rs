//! Supervised fine-tuning of Zen 7 adapters: loss on assistant tokens, gradient accumulation over
//! examples, global-norm clipping, AdamW over F32 master factors and a cosine schedule.

use std::collections::HashMap;
use std::path::Path;

use hanzo_ml::backprop::GradStore;
use hanzo_ml::{DType, Device, Result, Tensor, Var};
use hanzo_nn::optim::{AdamW, Optimizer, ParamsAdamW};

use crate::models::quantized_zen6::ModelWeights;
use crate::models::zen7_lora::Adapter;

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
    vars: Vec<Var>,
    opt: AdamW,
    config: Config,
    step: usize,
}

impl<'a> Trainer<'a> {
    pub fn new(model: &'a ModelWeights, adapter: Adapter, config: Config) -> Result<Self> {
        let vars = adapter.params();
        let opt = AdamW::new(
            vars.clone(),
            ParamsAdamW {
                lr: config.schedule.rate(0),
                weight_decay: config.weight_decay,
                ..Default::default()
            },
        )?;
        Ok(Self {
            model,
            adapter,
            vars,
            opt,
            config,
            step: 0,
        })
    }

    pub fn step_count(&self) -> usize {
        self.step
    }

    /// The summed loss and the gradient of the summed loss over `batch`, accumulated one example
    /// at a time so only one example's graph is alive.
    pub fn accumulate(&self, batch: &[Example]) -> Result<(f64, Vec<Tensor>)> {
        let mut total = 0.0;
        let mut sums: Vec<Option<Tensor>> = vec![None; self.vars.len()];
        for example in batch {
            let ids = Tensor::new(example.ids.as_slice(), self.device())?.unsqueeze(0)?;
            let (loss, found): (Tensor, Vec<Option<Tensor>>) = if self.config.checkpoint {
                self.model
                    .checkpointed_grads(&ids, &self.vars, |l| sft_loss(l, example))?
            } else {
                let loss = sft_loss(&self.model.forward_train(&ids)?, example)?;
                let grads = loss.backward()?;
                let found = self
                    .vars
                    .iter()
                    .map(|v| grads.get(v.as_tensor()).cloned())
                    .collect();
                (loss, found)
            };
            total += loss.to_scalar::<f32>()? as f64;
            for ((sum, var), g) in sums.iter_mut().zip(&self.vars).zip(found) {
                let _ = var;
                let g = g
                    .ok_or_else(|| hanzo_ml::Error::msg("an adapter factor has no gradient"))?
                    .to_dtype(DType::F32)?;
                *sum = Some(match sum.take() {
                    Some(s) => (s + g)?,
                    None => g,
                });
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
        let mut store = GradStore::default();
        for (var, g) in self.vars.iter().zip(grads) {
            store.insert(var.as_tensor(), (g * shrink)?);
        }
        let rate = self.config.schedule.rate(self.step);
        self.opt.set_learning_rate(rate);
        self.opt.step(&store)?;
        self.step += 1;
        Ok(Stats {
            loss: sum * inv,
            grad_norm,
            rate,
            tokens,
        })
    }

    /// F32 master factors and the step, for resuming; the BF16 serving adapter is written
    /// separately by [`Adapter::save`].
    pub fn checkpoint(&self, dir: &Path) -> Result<()> {
        std::fs::create_dir_all(dir).map_err(hanzo_ml::Error::msg)?;
        let mut tensors = HashMap::new();
        for (key, f) in &self.adapter.modules {
            tensors.insert(format!("{key}.lora_a"), f.a.as_tensor().clone());
            tensors.insert(format!("{key}.lora_b"), f.b.as_tensor().clone());
        }
        tensors.insert(
            "step".to_string(),
            Tensor::new(self.step as u32, &Device::Cpu)?,
        );
        hanzo_ml::safetensors::save(&tensors, dir.join("master.safetensors"))
    }

    /// Restores the master factors and the step. Optimizer moments restart from zero.
    pub fn resume(&mut self, dir: &Path) -> Result<()> {
        let tensors = hanzo_ml::safetensors::load(dir.join("master.safetensors"), self.device())?;
        for (key, f) in &self.adapter.modules {
            for (suffix, var) in [("lora_a", &f.a), ("lora_b", &f.b)] {
                let t = tensors
                    .get(&format!("{key}.{suffix}"))
                    .ok_or_else(|| hanzo_ml::Error::msg(format!("{key}.{suffix} not in master")))?;
                var.set(t)?;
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
