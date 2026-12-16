//! LLaDA: a masked diffusion language model (dLLM; GSAI-ML/LLaDA-8B, LLaDA-1.5).
//!
//! Architecture is a Llama-style pre-norm transformer (RMSNorm, RoPE, split
//! SwiGLU) with two differences from a causal decoder: attention is
//! BIDIRECTIONAL (no causal mask) and generation is by iterative masked
//! denoising rather than token-append. Supports Fast-dLLM Prefix & Dual block
//! KV-caching, confidence-threshold parallel unmasking, early EOS-block stop,
//! Gumbel-Max temperature sampling, and in-situ quantization (ISQ).
//! See `modeling_llada.py` (LLaDALlamaBlock) and Fast-dLLM (arXiv:2505.22618).

#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
use hanzo_ml::{DType, Device, IndexOp, Result, Tensor, D};
use hanzo_nn::{Embedding, Module};
use hanzo_quant::{IsqType, QuantMethod, QuantizedConfig, ReplicatedLayer, ShardedVarBuilder};
use rand::Rng;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

use crate::attention::{AttentionMask, SdpaParams};
use crate::device_map::{DeviceMapper, DummyDeviceMapper};
use crate::layers::{embedding, Activation, RmsNorm, RotaryEmbedding, Sdpa};
use crate::pipeline::text_models_inputs_processor::FlashParams;
use crate::pipeline::{IsqModel, IsqOrganization, UqffFullSer};
use crate::utils::progress::NiceProgressBar;
use crate::utils::unvarbuilder::UnVarBuilder;
use crate::utils::varbuilder_utils::{from_mmaped_safetensors, DeviceForLoadTensor};

// LLaDA uses the OLMo config schema (d_model/n_heads/mlp_hidden_size), not HF-llama names.
#[derive(Debug, Clone, Deserialize)]
pub struct Config {
    pub d_model: usize,
    pub n_heads: usize,
    pub n_kv_heads: Option<usize>,
    pub n_layers: usize,
    pub mlp_hidden_size: usize,
    pub vocab_size: usize,
    pub embedding_size: Option<usize>,
    pub rms_norm_eps: f64,
    pub rope_theta: f32,
    pub max_sequence_length: usize,
    pub mask_token_id: u32,
    pub eos_token_id: u32,
    #[serde(default)]
    pub include_bias: bool,
    #[serde(default)]
    pub quantization_config: Option<QuantizedConfig>,
}

impl Config {
    pub fn head_dim(&self) -> usize {
        self.d_model / self.n_heads
    }
    pub fn num_kv_heads(&self) -> usize {
        self.n_kv_heads.unwrap_or(self.n_heads)
    }
    pub fn embed_size(&self) -> usize {
        self.embedding_size.unwrap_or(self.vocab_size)
    }
}

/// KV-caching strategy for semi-autoregressive block diffusion (Fast-dLLM).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CacheMode {
    /// No KV cache: full-sequence forward `[0..total)` at every denoising step.
    None,
    /// Fast-dLLM Prefix KV cache: caches K/V for `[0..block_start)` once per block;
    /// denoising steps forward `[block_start..total)` with exact bidirectional attention
    /// over `[cached_prefix, active_block, suffix]`.
    Prefix,
    /// Fast-dLLM Dual KV cache: caches both prefix `[0..block_start)` and suffix
    /// `[block_end..total)` once per block; each denoising step forwards ONLY the
    /// `block_length` active tokens `[block_start..block_end)` attending to
    /// `[cached_prefix, active_block, cached_suffix]`.
    #[default]
    Dual,
}

impl CacheMode {
    pub fn from_env_str(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "none" | "off" | "false" | "0" => Some(Self::None),
            "prefix" => Some(Self::Prefix),
            "dual" => Some(Self::Dual),
            _ => None,
        }
    }
}

struct LayerKvCache {
    prefix: Option<(Tensor, Tensor)>,
    suffix: Option<(Tensor, Tensor)>,
}

struct Attention {
    q_proj: Arc<dyn QuantMethod>,
    k_proj: Arc<dyn QuantMethod>,
    v_proj: Arc<dyn QuantMethod>,
    attn_out: Arc<dyn QuantMethod>,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    rotary: Arc<RotaryEmbedding>,
    sdpa_params: SdpaParams,
}

impl Attention {
    fn load(vb: ShardedVarBuilder, cfg: &Config, rotary: Arc<RotaryEmbedding>) -> Result<Self> {
        let hidden = cfg.d_model;
        let head_dim = cfg.head_dim();
        let q_out = cfg.n_heads * head_dim;
        let kv_out = cfg.num_kv_heads() * head_dim;
        let quant = &cfg.quantization_config;
        let q_proj = ReplicatedLayer::new(hidden, q_out, quant, cfg.include_bias, vb.pp("q_proj"))?;
        let k_proj =
            ReplicatedLayer::new(hidden, kv_out, quant, cfg.include_bias, vb.pp("k_proj"))?;
        let v_proj =
            ReplicatedLayer::new(hidden, kv_out, quant, cfg.include_bias, vb.pp("v_proj"))?;
        let attn_out =
            ReplicatedLayer::new(q_out, hidden, quant, cfg.include_bias, vb.pp("attn_out"))?;
        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            attn_out,
            num_heads: cfg.n_heads,
            num_kv_heads: cfg.num_kv_heads(),
            head_dim,
            rotary,
            sdpa_params: SdpaParams {
                n_kv_groups: cfg.n_heads / cfg.num_kv_heads(),
                softcap: None,
                softmax_scale: 1.0 / (head_dim as f32).sqrt(),
                sliding_window: None,
                sinks: None,
            },
        })
    }

    fn project_qkv(
        &self,
        x: &Tensor,
        positions: &Tensor,
    ) -> Result<(Tensor, Tensor, Tensor, usize, usize)> {
        let (b, l, _) = x.dims3()?;
        let q = self.q_proj.forward(x)?;
        let k = self.k_proj.forward(x)?;
        let v = self.v_proj.forward(x)?;

        let q = q
            .reshape((b, l, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let k = k
            .reshape((b, l, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let v = v
            .reshape((b, l, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        let (q, k) = self.rotary.forward_positions(&q, &k, positions)?;
        Ok((q, k, v, b, l))
    }

    // Bidirectional attention over the whole sequence, no KV cache.
    fn forward(&self, x: &Tensor, positions: &Tensor, bidir: &FlashParams) -> Result<Tensor> {
        let (q, k, v, b, l) = self.project_qkv(x, positions)?;

        // AttentionMask::None + FlashParams{causal:false} => full bidirectional (pitfall 6).
        let y = Sdpa.run_attention(
            &q,
            &k,
            &v,
            &AttentionMask::None,
            Some(bidir),
            &self.sdpa_params,
        )?;
        let y = y.transpose(1, 2)?.reshape((b, l, ()))?;
        self.attn_out.forward(&y)
    }

    // Full bidirectional forward that captures post-RoPE prefix `[0..prefix_len)` and
    // optional suffix `[suffix_start..L)` K/V tensors for subsequent active-block steps.
    fn forward_populate(
        &self,
        x: &Tensor,
        positions: &Tensor,
        bidir: &FlashParams,
        prefix_len: usize,
        suffix_start: Option<usize>,
    ) -> Result<(Tensor, LayerKvCache)> {
        let (q, k, v, b, l) = self.project_qkv(x, positions)?;

        let prefix = if prefix_len > 0 {
            Some((
                k.narrow(2, 0, prefix_len)?.contiguous()?,
                v.narrow(2, 0, prefix_len)?.contiguous()?,
            ))
        } else {
            None
        };
        let suffix = match suffix_start {
            Some(s) if s < l => Some((
                k.narrow(2, s, l - s)?.contiguous()?,
                v.narrow(2, s, l - s)?.contiguous()?,
            )),
            _ => None,
        };

        let y = Sdpa.run_attention(
            &q,
            &k,
            &v,
            &AttentionMask::None,
            Some(bidir),
            &self.sdpa_params,
        )?;
        let y = y.transpose(1, 2)?.reshape((b, l, ()))?;
        let out = self.attn_out.forward(&y)?;
        Ok((out, LayerKvCache { prefix, suffix }))
    }

    // Active-block bidirectional forward: `x` holds ONLY `[block_start..block_end)`
    // with RoPE offset `block_start`; attends over `[prefix, active, suffix]`.
    fn forward_cached(
        &self,
        x: &Tensor,
        positions: &Tensor,
        bidir: &FlashParams,
        cache: &LayerKvCache,
    ) -> Result<Tensor> {
        let (q, k, v, b, l) = self.project_qkv(x, positions)?;

        let (k_full, v_full) = match (&cache.prefix, &cache.suffix) {
            (None, None) => (k, v),
            (Some((pk, pv)), None) => (Tensor::cat(&[pk, &k], 2)?, Tensor::cat(&[pv, &v], 2)?),
            (None, Some((sk, sv))) => (Tensor::cat(&[&k, sk], 2)?, Tensor::cat(&[&v, sv], 2)?),
            (Some((pk, pv)), Some((sk, sv))) => (
                Tensor::cat(&[pk, &k, sk], 2)?,
                Tensor::cat(&[pv, &v, sv], 2)?,
            ),
        };

        let y = Sdpa.run_attention(
            &q,
            &k_full,
            &v_full,
            &AttentionMask::None,
            Some(bidir),
            &self.sdpa_params,
        )?;
        let y = y.transpose(1, 2)?.reshape((b, l, ()))?;
        self.attn_out.forward(&y)
    }
}

struct Mlp {
    ff_proj: Arc<dyn QuantMethod>,
    up_proj: Arc<dyn QuantMethod>,
    ff_out: Arc<dyn QuantMethod>,
    act: Activation,
}

impl Mlp {
    fn load(vb: ShardedVarBuilder, cfg: &Config) -> Result<Self> {
        let hidden = cfg.d_model;
        let inter = cfg.mlp_hidden_size;
        let quant = &cfg.quantization_config;
        Ok(Self {
            ff_proj: ReplicatedLayer::new(
                hidden,
                inter,
                quant,
                cfg.include_bias,
                vb.pp("ff_proj"),
            )?,
            up_proj: ReplicatedLayer::new(
                hidden,
                inter,
                quant,
                cfg.include_bias,
                vb.pp("up_proj"),
            )?,
            ff_out: ReplicatedLayer::new(inter, hidden, quant, cfg.include_bias, vb.pp("ff_out"))?,
            act: Activation::Silu,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let gate = self.act.forward(&self.ff_proj.forward(x)?)?;
        let up = self.up_proj.forward(x)?;
        self.ff_out.forward(&(gate * up)?)
    }
}

struct Block {
    attn_norm: RmsNorm,
    attn: Attention,
    ff_norm: RmsNorm,
    mlp: Mlp,
}

impl Block {
    fn load(vb: ShardedVarBuilder, cfg: &Config, rotary: Arc<RotaryEmbedding>) -> Result<Self> {
        Ok(Self {
            attn_norm: RmsNorm::new(cfg.d_model, cfg.rms_norm_eps, vb.pp("attn_norm"))?,
            attn: Attention::load(vb.clone(), cfg, rotary)?,
            ff_norm: RmsNorm::new(cfg.d_model, cfg.rms_norm_eps, vb.pp("ff_norm"))?,
            mlp: Mlp::load(vb.clone(), cfg)?,
        })
    }

    fn forward(&self, x: &Tensor, positions: &Tensor, bidir: &FlashParams) -> Result<Tensor> {
        let x = (x + self
            .attn
            .forward(&self.attn_norm.forward(x)?, positions, bidir)?)?;
        let out = (&x + self.mlp.forward(&self.ff_norm.forward(&x)?)?)?;
        Ok(out)
    }

    fn forward_populate(
        &self,
        x: &Tensor,
        positions: &Tensor,
        bidir: &FlashParams,
        prefix_len: usize,
        suffix_start: Option<usize>,
    ) -> Result<(Tensor, LayerKvCache)> {
        let (attn_out, cache) = self.attn.forward_populate(
            &self.attn_norm.forward(x)?,
            positions,
            bidir,
            prefix_len,
            suffix_start,
        )?;
        let x = (x + attn_out)?;
        let out = (&x + self.mlp.forward(&self.ff_norm.forward(&x)?)?)?;
        Ok((out, cache))
    }

    fn forward_cached(
        &self,
        x: &Tensor,
        positions: &Tensor,
        bidir: &FlashParams,
        cache: &LayerKvCache,
    ) -> Result<Tensor> {
        let x = (x + self.attn.forward_cached(
            &self.attn_norm.forward(x)?,
            positions,
            bidir,
            cache,
        )?)?;
        let out = (&x + self.mlp.forward(&self.ff_norm.forward(&x)?)?)?;
        Ok(out)
    }
}

pub struct Model {
    wte: Embedding,
    blocks: Vec<Block>,
    ln_f: RmsNorm,
    ff_out: Arc<dyn QuantMethod>,
    device: Device,
    #[allow(dead_code)]
    dtype: DType,
    mapper: Box<dyn DeviceMapper + Send + Sync>,
    pub cfg: Config,
}

impl Model {
    pub fn new(
        cfg: &Config,
        vb: ShardedVarBuilder,
        device: &Device,
        multi_progress: &Arc<indicatif::MultiProgress>,
    ) -> Result<Self> {
        let vb_t = vb.pp("model").pp("transformer");
        let wte = embedding(
            cfg.embed_size(),
            cfg.d_model,
            vb_t.pp("wte"),
            &cfg.quantization_config,
        )?;
        let ln_f = RmsNorm::new(cfg.d_model, cfg.rms_norm_eps, vb_t.pp("ln_f"))?;
        let ff_out = ReplicatedLayer::new(
            cfg.d_model,
            cfg.embed_size(),
            &cfg.quantization_config,
            false,
            vb_t.pp("ff_out"),
        )?;
        let rotary = Arc::new(RotaryEmbedding::new(
            cfg.rope_theta,
            cfg.head_dim(),
            cfg.max_sequence_length,
            device,
            true,
            vb.dtype(),
        )?);
        let vb_blocks = vb_t.pp("blocks");
        let blocks =
            NiceProgressBar::<_, 'b'>(0..cfg.n_layers, "Loading repeating layers", multi_progress)
                .par_iter_if_isq(|i| Block::load(vb_blocks.pp(i), cfg, rotary.clone()))?;
        Ok(Self {
            wte,
            blocks,
            ln_f,
            ff_out,
            device: device.clone(),
            dtype: vb.dtype(),
            mapper: Box::new(DummyDeviceMapper {
                nm_device: device.clone(),
            }),
            cfg: cfg.clone(),
        })
    }

    pub fn device(&self) -> &Device {
        &self.device
    }
    #[allow(dead_code)]
    pub fn dtype(&self) -> DType {
        self.dtype
    }
    pub fn max_seq_len(&self) -> usize {
        self.cfg.max_sequence_length
    }

    // Full-sequence logits [B, L, vocab] at every position (diffusion needs all positions).
    // `seqlen_offsets` are per-sequence RoPE start offsets (all-zero for a fresh sequence).
    pub fn forward(&self, input_ids: &Tensor, seqlen_offsets: &[usize]) -> Result<Tensor> {
        let bidir = FlashParams::empty(false);
        let positions = self.rope_positions(seqlen_offsets)?;
        let mut x = self.wte.forward(input_ids)?;
        for block in &self.blocks {
            x = block.forward(&x, &positions, &bidir)?;
        }
        let x = self.ln_f.forward(&x)?;
        self.ff_out.forward(&x)
    }

    // Runs a full bidirectional pass over `input_ids` (`[1, L]`), captures per-layer
    // prefix `[0..block_start)` and optional suffix `[suffix_start..L)` K/V caches,
    // and projects ONLY `[block_start..block_start + block_len)` through `ln_f` + `ff_out`.
    fn forward_populate_cache(
        &self,
        input_ids: &Tensor,
        block_start: usize,
        block_len: usize,
        suffix_start: Option<usize>,
    ) -> Result<(Tensor, Vec<LayerKvCache>)> {
        let bidir = FlashParams::empty(false);
        let positions = self.rope_positions(&[0])?;
        let mut x = self.wte.forward(input_ids)?;
        let mut caches = Vec::with_capacity(self.blocks.len());
        for block in &self.blocks {
            let (next_x, cache) =
                block.forward_populate(&x, &positions, &bidir, block_start, suffix_start)?;
            x = next_x;
            caches.push(cache);
        }
        let x_blk = x.narrow(1, block_start, block_len)?;
        let x_blk = self.ln_f.forward(&x_blk)?;
        let logits = self.ff_out.forward(&x_blk)?;
        Ok((logits, caches))
    }

    // Runs a cached forward over `tail_ids` starting at RoPE offset `block_start`
    // (`[1, cur_block_len]` in Dual mode, `[1, total - block_start]` in Prefix mode),
    // attending over `[cached_prefix, tail, cached_suffix]`, and projects ONLY the
    // leading `block_len` active-block positions through `ln_f` + `ff_out`.
    fn forward_with_cache(
        &self,
        tail_ids: &Tensor,
        block_start: usize,
        block_len: usize,
        caches: &[LayerKvCache],
    ) -> Result<Tensor> {
        let bidir = FlashParams::empty(false);
        let positions = self.rope_positions(&[block_start])?;
        let mut x = self.wte.forward(tail_ids)?;
        for (block, cache) in self.blocks.iter().zip(caches.iter()) {
            x = block.forward_cached(&x, &positions, &bidir, cache)?;
        }
        let x_blk = if x.dim(1)? > block_len {
            x.narrow(1, 0, block_len)?
        } else {
            x
        };
        let x_blk = self.ln_f.forward(&x_blk)?;
        self.ff_out.forward(&x_blk)
    }

    fn rope_positions(&self, seqlen_offsets: &[usize]) -> Result<Tensor> {
        let positions: Vec<u32> = seqlen_offsets.iter().map(|&o| o as u32).collect();
        let n = positions.len();
        Tensor::from_vec(positions, n, &self.device)
    }
}

impl IsqModel for Model {
    fn get_layers(
        &mut self,
    ) -> (
        Vec<(&mut Arc<dyn QuantMethod>, Option<usize>)>,
        &dyn DeviceMapper,
    ) {
        let mut tensors = Vec::with_capacity(1 + self.blocks.len() * 7);
        tensors.push((&mut self.ff_out, None));
        for (i, block) in self.blocks.iter_mut().enumerate() {
            tensors.push((&mut block.attn.q_proj, Some(i)));
            tensors.push((&mut block.attn.k_proj, Some(i)));
            tensors.push((&mut block.attn.v_proj, Some(i)));
            tensors.push((&mut block.attn.attn_out, Some(i)));
            tensors.push((&mut block.mlp.ff_proj, Some(i)));
            tensors.push((&mut block.mlp.up_proj, Some(i)));
            tensors.push((&mut block.mlp.ff_out, Some(i)));
        }
        (tensors, &*self.mapper)
    }

    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        let uvb_t = uvb.pp("model").pp("transformer");
        uvb_t.pp("wte").add(&self.wte);
        uvb_t.pp("ln_f").add(&self.ln_f);
        for (i, block) in self.blocks.iter().enumerate() {
            let uvb_b = uvb_t.pp("blocks").pp(i);
            uvb_b.pp("attn_norm").add(&block.attn_norm);
            uvb_b.pp("ff_norm").add(&block.ff_norm);
        }
        uvb.to_safetensors()
    }

    fn imatrix_names(&self) -> Result<Vec<Option<String>>> {
        let mut names = Vec::with_capacity(1 + self.blocks.len() * 7);
        names.push(None);
        for i in 0..self.blocks.len() {
            names.push(Some(format!("blk.{i}.attn_q.weight")));
            names.push(Some(format!("blk.{i}.attn_k.weight")));
            names.push(Some(format!("blk.{i}.attn_v.weight")));
            names.push(Some(format!("blk.{i}.attn_output.weight")));
            names.push(Some(format!("blk.{i}.ffn_gate.weight")));
            names.push(Some(format!("blk.{i}.ffn_up.weight")));
            names.push(Some(format!("blk.{i}.ffn_down.weight")));
        }
        Ok(names)
    }
}

#[derive(Debug, Clone)]
pub struct GenParams {
    pub gen_length: usize,
    pub steps: usize,
    pub block_length: usize,
    /// KV-cache mode (`None` | `Prefix` | `Dual`). Default: `CacheMode::Dual`.
    pub cache_mode: CacheMode,
    /// Confidence-threshold parallel unmasking (`Some(tau)` unmasks all masked
    /// positions in the active block with confidence >= `tau`, guaranteed at least
    /// `schedule[step]` or 1 token; `None` disables for strict fixed-step mode).
    pub confidence_threshold: Option<f32>,
    /// Stop denoising further blocks once an EOS/EOT token is committed in a finished block.
    pub stop_on_eos_block: bool,
    /// Token IDs that trigger early EOS-block stop (falls back to `cfg.eos_token_id` if empty).
    pub eos_token_ids: Vec<u32>,
    /// Gumbel-Max sampling temperature (`<= 0.0` is exact deterministic greedy).
    pub temperature: f32,
}

impl Default for GenParams {
    fn default() -> Self {
        Self {
            gen_length: 128,
            steps: 128,
            block_length: 32,
            cache_mode: CacheMode::Dual,
            confidence_threshold: None,
            stop_on_eos_block: true,
            eos_token_ids: Vec::new(),
            temperature: 0.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenStats {
    pub steps_executed: usize,
    pub max_steps: usize,
    pub tokens_generated: usize,
    pub tokens_per_step: f32,
    pub cache_mode: CacheMode,
    pub early_stopped: bool,
}

// Linear noise schedule: how many masked tokens to unmask at each step (base + a
// leading remainder), summing to the block's mask count. See LLaDA generate.py.
fn num_transfer_tokens(mask_count: usize, steps: usize) -> Vec<usize> {
    let steps = steps.max(1);
    let base = mask_count / steps;
    let rem = mask_count % steps;
    (0..steps).map(|i| base + usize::from(i < rem)).collect()
}

// Select candidate token IDs and their unperturbed softmax confidences for a block's
// logits `[block_len, vocab]` (F32). Greedy (`temperature <= 0.0`) runs entirely on-device;
// `temperature > 0.0` applies f64 Gumbel-Max noise (`l_v + T * (-ln(-ln(u)))`).
// `mask_token_id` marks an undecided position, so it is never a candidate: its logit is
// removed before the softmax and confidences are normalized over the other tokens.
fn sample_block_logits(
    logits: &Tensor,
    temperature: f32,
    mask_token_id: u32,
) -> Result<(Vec<u32>, Vec<f32>)> {
    let vocab = logits.dim(D::Minus1)?;
    let mut bias = vec![0.0f32; vocab];
    if let Some(b) = bias.get_mut(mask_token_id as usize) {
        *b = f32::NEG_INFINITY;
    }
    let logits = &logits.broadcast_add(&Tensor::from_vec(bias, (1, vocab), logits.device())?)?;
    let probs = hanzo_nn::ops::softmax_last_dim(logits)?;
    if temperature <= 0.0 {
        let x0 = logits.argmax(D::Minus1)?.to_vec1::<u32>()?;
        let conf = probs.max(D::Minus1)?.to_vec1::<f32>()?;
        return Ok((x0, conf));
    }

    let logits_vec = logits.to_vec2::<f32>()?;
    let probs_vec = probs.to_vec2::<f32>()?;
    let temp = f64::from(temperature);
    let mut rng = rand::rng();
    let mut x0 = Vec::with_capacity(logits_vec.len());
    let mut conf = Vec::with_capacity(logits_vec.len());

    for (row, prob_row) in logits_vec.iter().zip(probs_vec.iter()) {
        let mut best_id = 0u32;
        let mut best_score = f64::NEG_INFINITY;
        for (v, &l) in row.iter().enumerate() {
            let u: f64 = rng.random_range(1e-12f64..1.0f64);
            let gumbel = -(-u.ln()).ln();
            let score = f64::from(l) + temp * gumbel;
            if score > best_score {
                best_score = score;
                best_id = v as u32;
            }
        }
        x0.push(best_id);
        conf.push(prob_row[best_id as usize]);
    }
    Ok((x0, conf))
}

impl Model {
    // Masked-diffusion generation with rich execution statistics.
    // Supports Fast-dLLM Prefix & Dual KV-caching, confidence-threshold parallel
    // unmasking, early EOS-block stop, and Gumbel-Max temperature sampling.
    pub fn generate_with_stats(
        &self,
        prompt: &[u32],
        params: &GenParams,
    ) -> Result<(Vec<u32>, GenStats)> {
        let mask = self.cfg.mask_token_id;
        let prompt_len = prompt.len();
        let gen_length = params.gen_length;
        if gen_length == 0 {
            return Ok((
                Vec::new(),
                GenStats {
                    steps_executed: 0,
                    max_steps: 0,
                    tokens_generated: 0,
                    tokens_per_step: 0.0,
                    cache_mode: params.cache_mode,
                    early_stopped: false,
                },
            ));
        }

        let block_length = params.block_length.max(1).min(gen_length);
        let total = prompt_len + gen_length;
        let mut x = Vec::with_capacity(total);
        x.extend_from_slice(prompt);
        x.extend(std::iter::repeat_n(mask, gen_length));

        let num_blocks = gen_length.div_ceil(block_length);
        let steps_per_block = (params.steps / num_blocks).max(1);
        let max_steps = num_blocks * steps_per_block;
        let eos_ids: &[u32] = if params.eos_token_ids.is_empty() {
            std::slice::from_ref(&self.cfg.eos_token_id)
        } else {
            &params.eos_token_ids
        };

        let mut steps_executed = 0usize;
        let mut completed_end = prompt_len;
        let mut early_stopped = false;

        for nb in 0..num_blocks {
            let block_start = prompt_len + nb * block_length;
            let block_end = (block_start + block_length).min(total);
            let cur_block_len = block_end - block_start;
            let schedule = num_transfer_tokens(cur_block_len, steps_per_block);

            let mut block_cache: Option<Vec<LayerKvCache>> = None;

            for (step_idx, &k) in schedule.iter().enumerate() {
                if !x[block_start..block_end].contains(&mask) {
                    break;
                }

                let block_logits = match params.cache_mode {
                    CacheMode::None => {
                        let input = Tensor::from_vec(x.clone(), (1, total), &self.device)?;
                        self.forward(&input, &[0])?
                            .i(0)?
                            .narrow(0, block_start, cur_block_len)?
                            .to_dtype(DType::F32)?
                    }
                    CacheMode::Prefix => match &block_cache {
                        None => {
                            let input = Tensor::from_vec(x.clone(), (1, total), &self.device)?;
                            let (logits, caches) = self.forward_populate_cache(
                                &input,
                                block_start,
                                cur_block_len,
                                None,
                            )?;
                            block_cache = Some(caches);
                            logits.i(0)?.to_dtype(DType::F32)?
                        }
                        Some(caches) => {
                            let tail_len = total - block_start;
                            let tail_input = Tensor::from_vec(
                                x[block_start..total].to_vec(),
                                (1, tail_len),
                                &self.device,
                            )?;
                            self.forward_with_cache(
                                &tail_input,
                                block_start,
                                cur_block_len,
                                caches,
                            )?
                            .i(0)?
                            .to_dtype(DType::F32)?
                        }
                    },
                    CacheMode::Dual => match &block_cache {
                        None => {
                            let input = Tensor::from_vec(x.clone(), (1, total), &self.device)?;
                            let suffix_start = (block_end < total).then_some(block_end);
                            let (logits, caches) = self.forward_populate_cache(
                                &input,
                                block_start,
                                cur_block_len,
                                suffix_start,
                            )?;
                            block_cache = Some(caches);
                            logits.i(0)?.to_dtype(DType::F32)?
                        }
                        Some(caches) => {
                            let block_input = Tensor::from_vec(
                                x[block_start..block_end].to_vec(),
                                (1, cur_block_len),
                                &self.device,
                            )?;
                            self.forward_with_cache(
                                &block_input,
                                block_start,
                                cur_block_len,
                                caches,
                            )?
                            .i(0)?
                            .to_dtype(DType::F32)?
                        }
                    },
                };

                steps_executed += 1;

                let (x0, conf) = sample_block_logits(&block_logits, params.temperature, mask)?;

                let mut cands: Vec<(usize, f32)> = (0..cur_block_len)
                    .filter(|&j| x[block_start + j] == mask)
                    .map(|j| (j, conf[j]))
                    .collect();
                cands.sort_by(|a, b| b.1.total_cmp(&a.1));

                let is_last_step = step_idx + 1 == schedule.len();
                let to_unmask = if is_last_step {
                    cands.len()
                } else if let Some(tau) = params.confidence_threshold {
                    let above_tau = cands.iter().take_while(|&&(_, c)| c >= tau).count();
                    above_tau.max(k).max(1).min(cands.len())
                } else {
                    k.min(cands.len())
                };

                for &(j, _) in cands.iter().take(to_unmask) {
                    x[block_start + j] = x0[j];
                }

                if !x[block_start..block_end].contains(&mask) {
                    break;
                }
            }

            completed_end = block_end;

            if params.stop_on_eos_block
                && x[block_start..block_end]
                    .iter()
                    .any(|t| eos_ids.contains(t))
            {
                if nb + 1 < num_blocks {
                    early_stopped = true;
                }
                break;
            }
        }

        let generated = x[prompt_len..completed_end].to_vec();
        let tokens_generated = generated.len();
        let tokens_per_step = if steps_executed > 0 {
            tokens_generated as f32 / steps_executed as f32
        } else {
            0.0
        };
        let stats = GenStats {
            steps_executed,
            max_steps,
            tokens_generated,
            tokens_per_step,
            cache_mode: params.cache_mode,
            early_stopped,
        };
        Ok((generated, stats))
    }

    // Backwards-compatible wrapper returning the generated response tokens.
    #[allow(dead_code)]
    pub fn generate(&self, prompt: &[u32], params: &GenParams) -> Result<Vec<u32>> {
        Ok(self.generate_with_stats(prompt, params)?.0)
    }
}

#[allow(dead_code)]
pub(crate) fn load_from_dir(dir: &std::path::Path, device: &Device, dtype: DType) -> Result<Model> {
    load_from_dir_isq(dir, device, dtype, None)
}

#[allow(dead_code)]
pub(crate) fn load_from_dir_isq(
    dir: &std::path::Path,
    device: &Device,
    dtype: DType,
    isq: Option<IsqType>,
) -> Result<Model> {
    let cfg_str = std::fs::read_to_string(dir.join("config.json")).map_err(hanzo_ml::Error::msg)?;
    let cfg: Config = serde_json::from_str(&cfg_str).map_err(hanzo_ml::Error::msg)?;
    let mut st: Vec<std::path::PathBuf> = std::fs::read_dir(dir)
        .map_err(hanzo_ml::Error::msg)?
        .filter_map(|e| {
            let p = e.ok()?.path();
            (p.extension().is_some_and(|x| x == "safetensors")).then_some(p)
        })
        .collect();
    st.sort();
    let vb = from_mmaped_safetensors(
        st,
        vec![],
        Some(dtype),
        device,
        vec![None],
        true,
        None,
        |_| true,
        Arc::new(|_| DeviceForLoadTensor::Base),
    )?;
    let multi_progress = Arc::new(indicatif::MultiProgress::new());
    let mut model = Model::new(&cfg, vb, device, &multi_progress)?;
    if let Some(isq_type) = isq {
        let tok = tokenizers::Tokenizer::from_file(dir.join("tokenizer.json"))
            .map_err(hanzo_ml::Error::msg)?;
        model.quantize(
            Some(isq_type),
            device.clone(),
            None,
            true,
            None,
            IsqOrganization::Default,
            true,
            None,
            UqffFullSer {
                tokenizer: &tok,
                template_filename: &None,
                generation_config: None,
                config: cfg_str,
                processor_filename: &None,
                preprocessor_filename: &None,
                modules: None,
                module_paths: None,
            },
            multi_progress,
        )?;
    }
    Ok(model)
}

#[cfg(test)]
mod tests {
    use super::*;
    use hanzo_quant::ShardedSafeTensors;
    use std::collections::HashMap;

    fn best_test_device() -> Device {
        #[cfg(feature = "metal")]
        if let Ok(dev) = Device::new_metal(0) {
            return dev;
        }
        Device::cuda_if_available(0).unwrap_or(Device::Cpu)
    }

    // Builds a deterministic tiny LLaDA model entirely in memory on CPU for fast unit tests.
    // If `dominant_token` is `Some((tok_id, logit_boost))`, biases `ff_out` so every position
    // predicts `tok_id` with very high confidence (useful for testing threshold & EOS stop).
    fn synthetic_model(n_layers: usize, dominant_token: Option<(usize, f32)>) -> (Model, Config) {
        let d_model = 16;
        let n_heads = 4;
        let n_kv_heads = 2;
        let head_dim = d_model / n_heads;
        let kv_out = n_kv_heads * head_dim;
        let mlp_hidden = 32;
        let vocab_size = 64;
        let mask_token_id = 62u32;
        let eos_token_id = 63u32;

        let cfg = Config {
            d_model,
            n_heads,
            n_kv_heads: Some(n_kv_heads),
            n_layers,
            mlp_hidden_size: mlp_hidden,
            vocab_size,
            embedding_size: Some(vocab_size),
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            max_sequence_length: 128,
            mask_token_id,
            eos_token_id,
            include_bias: false,
            quantization_config: None,
        };

        let mut tensors: HashMap<String, Tensor> = HashMap::new();
        let det_tensor = |rows: usize, cols: usize, seed: usize| -> Tensor {
            let mut data = Vec::with_capacity(rows * cols);
            for idx in 0..(rows * cols) {
                let x = ((idx * 31 + seed * 97 + 13) % 251) as f32 / 251.0 - 0.5;
                data.push(x * 0.35);
            }
            Tensor::from_vec(data, (rows, cols), &Device::Cpu).unwrap()
        };
        let ones = |n: usize| -> Tensor { Tensor::ones(n, DType::F32, &Device::Cpu).unwrap() };

        // Make token embeddings clearly distinct (especially the mask token vs others).
        let mut wte_data = vec![0.0f32; vocab_size * d_model];
        for tok in 0..vocab_size {
            for d in 0..d_model {
                let angle = (tok as f32 + 1.0) * (d as f32 + 1.0) * 0.27;
                wte_data[tok * d_model + d] = angle.sin() * 0.6 + 0.1;
            }
        }
        tensors.insert(
            "model.transformer.wte.weight".to_string(),
            Tensor::from_vec(wte_data, (vocab_size, d_model), &Device::Cpu).unwrap(),
        );
        tensors.insert("model.transformer.ln_f.weight".to_string(), ones(d_model));

        let ff_out_w = if let Some((tok_id, boost)) = dominant_token {
            let mut data = vec![0.0f32; vocab_size * d_model];
            for d in 0..d_model {
                data[tok_id * d_model + d] = boost;
            }
            // Ensure ln_f(x) has positive dot product with the boosted row: make wte positive
            // and attn/mlp small enough that residual dominates cleanly.
            tensors.insert(
                "model.transformer.wte.weight".to_string(),
                Tensor::full(1.0f32, (vocab_size, d_model), &Device::Cpu).unwrap(),
            );
            Tensor::from_vec(data, (vocab_size, d_model), &Device::Cpu).unwrap()
        } else {
            det_tensor(vocab_size, d_model, 7)
        };
        tensors.insert("model.transformer.ff_out.weight".to_string(), ff_out_w);

        for i in 0..n_layers {
            let p = format!("model.transformer.blocks.{i}");
            let scale = if dominant_token.is_some() {
                0.01f32
            } else {
                1.0f32
            };
            tensors.insert(format!("{p}.attn_norm.weight"), ones(d_model));
            tensors.insert(format!("{p}.ff_norm.weight"), ones(d_model));
            tensors.insert(
                format!("{p}.q_proj.weight"),
                (det_tensor(d_model, d_model, 10 + i * 7) * f64::from(scale)).unwrap(),
            );
            tensors.insert(
                format!("{p}.k_proj.weight"),
                (det_tensor(kv_out, d_model, 11 + i * 7) * f64::from(scale)).unwrap(),
            );
            tensors.insert(
                format!("{p}.v_proj.weight"),
                (det_tensor(kv_out, d_model, 12 + i * 7) * f64::from(scale)).unwrap(),
            );
            tensors.insert(
                format!("{p}.attn_out.weight"),
                (det_tensor(d_model, d_model, 13 + i * 7) * f64::from(scale)).unwrap(),
            );
            tensors.insert(
                format!("{p}.ff_proj.weight"),
                (det_tensor(mlp_hidden, d_model, 14 + i * 7) * f64::from(scale)).unwrap(),
            );
            tensors.insert(
                format!("{p}.up_proj.weight"),
                (det_tensor(mlp_hidden, d_model, 15 + i * 7) * f64::from(scale)).unwrap(),
            );
            tensors.insert(
                format!("{p}.ff_out.weight"),
                (det_tensor(d_model, mlp_hidden, 16 + i * 7) * f64::from(scale)).unwrap(),
            );
        }

        let vb = ShardedSafeTensors::wrap_with_dummy_regexes(
            Box::new(tensors),
            DType::F32,
            Device::Cpu,
            None,
        );
        let model = Model::new(
            &cfg,
            vb,
            &Device::Cpu,
            &Arc::new(indicatif::MultiProgress::new()),
        )
        .unwrap();
        (model, cfg)
    }

    #[test]
    fn llada_unit_bidirectional_attention() {
        let (model, _) = synthetic_model(2, None);
        let seq_a = Tensor::from_vec(vec![1u32, 2, 3, 4, 5, 6], (1, 6), &Device::Cpu).unwrap();
        let seq_b = Tensor::from_vec(vec![1u32, 2, 3, 4, 5, 42], (1, 6), &Device::Cpu).unwrap();

        let logits_a = model.forward(&seq_a, &[0]).unwrap().i((0, 0)).unwrap();
        let logits_b = model.forward(&seq_b, &[0]).unwrap().i((0, 0)).unwrap();
        let diff = (logits_a - logits_b)
            .unwrap()
            .abs()
            .unwrap()
            .max(0)
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(
            diff > 1e-4,
            "mutating the last token must affect position 0 logits under bidirectional attention (diff={diff})"
        );
    }

    #[test]
    fn llada_unit_prefix_and_dual_cache_exactness() {
        let (model, cfg) = synthetic_model(2, None);
        let prompt = vec![1u32, 2, 3, 4, 5, 6];
        let block_start = prompt.len();
        let block_len = 4;
        let total = prompt.len() + 8;

        let mut seq = prompt.clone();
        seq.extend(std::iter::repeat_n(cfg.mask_token_id, 8));
        let full_in = Tensor::from_vec(seq.clone(), (1, total), &Device::Cpu).unwrap();

        // 1. Dual cache populate on [0..total) must match full forward at [block_start..block_end) exactly.
        let ref_logits = model
            .forward(&full_in, &[0])
            .unwrap()
            .i(0)
            .unwrap()
            .narrow(0, block_start, block_len)
            .unwrap();
        let (dual_logits, dual_caches) = model
            .forward_populate_cache(
                &full_in,
                block_start,
                block_len,
                Some(block_start + block_len),
            )
            .unwrap();
        let dual_diff = (&ref_logits - &dual_logits.i(0).unwrap())
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(
            dual_diff < 1e-5,
            "Dual cache step-0 logits must match full forward (diff={dual_diff})"
        );

        // 2. Cached forward with UNCHANGED block tokens in Dual mode must match exact forward
        //    to floating-point precision, verifying exact RoPE offsets and KV concatenation!
        let blk_in = Tensor::from_vec(
            seq[block_start..block_start + block_len].to_vec(),
            (1, block_len),
            &Device::Cpu,
        )
        .unwrap();
        let cached_logits = model
            .forward_with_cache(&blk_in, block_start, block_len, &dual_caches)
            .unwrap()
            .i(0)
            .unwrap();
        let cached_diff = (&ref_logits - &cached_logits)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(
            cached_diff < 1e-4,
            "Dual cached active-block forward with unchanged tokens must match full forward (diff={cached_diff})"
        );

        // 3. Prefix cache populate + cached tail forward on [block_start..total) must also match
        //    the FULL [0..total) reference forward to floating-point precision!
        let (pref_logits, pref_caches) = model
            .forward_populate_cache(&full_in, block_start, block_len, None)
            .unwrap();
        let pref_step0_diff = (&ref_logits - &pref_logits.i(0).unwrap())
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(
            pref_step0_diff < 1e-5,
            "Prefix step-0 diff={pref_step0_diff}"
        );

        let tail_in = Tensor::from_vec(
            seq[block_start..total].to_vec(),
            (1, total - block_start),
            &Device::Cpu,
        )
        .unwrap();
        let pref_cached = model
            .forward_with_cache(&tail_in, block_start, block_len, &pref_caches)
            .unwrap()
            .i(0)
            .unwrap();
        let pref_cached_diff = (&ref_logits - &pref_cached)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(
            pref_cached_diff < 1e-4,
            "Prefix cached tail forward with unchanged tokens must match full forward (diff={pref_cached_diff})"
        );

        // 4. Full multi-block generation in all 3 modes completes with zero remaining mask tokens.
        for mode in [CacheMode::None, CacheMode::Prefix, CacheMode::Dual] {
            let params = GenParams {
                gen_length: 8,
                steps: 8,
                block_length: 4,
                cache_mode: mode,
                confidence_threshold: None,
                stop_on_eos_block: false,
                ..Default::default()
            };
            let (out, stats) = model.generate_with_stats(&prompt, &params).unwrap();
            assert_eq!(out.len(), 8);
            assert!(
                !out.contains(&cfg.mask_token_id),
                "no mask tokens may remain ({mode:?})"
            );
            assert_eq!(stats.steps_executed, 8);
            assert_eq!(stats.max_steps, 8);
            assert_eq!(stats.tokens_generated, 8);
            assert_eq!(stats.cache_mode, mode);
            assert!(!stats.early_stopped);
        }
    }

    #[test]
    fn llada_unit_confidence_threshold_parallel_unmasking() {
        // Token 7 gets huge logit boost -> softmax confidence ~1.0 at every position.
        let (model, cfg) = synthetic_model(1, Some((7, 10.0)));
        let prompt = vec![1u32, 2, 3, 4];
        let params = GenParams {
            gen_length: 16,
            steps: 16,
            block_length: 8,
            cache_mode: CacheMode::Dual,
            confidence_threshold: Some(0.90),
            stop_on_eos_block: false,
            ..Default::default()
        };
        let (out, stats) = model.generate_with_stats(&prompt, &params).unwrap();
        assert_eq!(out, vec![7u32; 16]);
        assert!(!out.contains(&cfg.mask_token_id));
        // Each block of 8 unmasks all 8 tokens in 1 step -> 2 steps total instead of 16!
        assert_eq!(stats.steps_executed, 2);
        assert_eq!(stats.max_steps, 16);
        assert_eq!(stats.tokens_generated, 16);
        assert!((stats.tokens_per_step - 8.0).abs() < 1e-4);
        assert!(!stats.early_stopped);
    }

    #[test]
    fn llada_unit_early_eos_block_stop() {
        // Token 63 is cfg.eos_token_id -> predicted on block 0 with ~1.0 confidence.
        let (model, cfg) = synthetic_model(1, Some((63, 10.0)));
        let prompt = vec![1u32, 2, 3, 4];

        let params_stop = GenParams {
            gen_length: 16,
            steps: 16,
            block_length: 4,
            cache_mode: CacheMode::Dual,
            confidence_threshold: Some(0.90),
            stop_on_eos_block: true,
            eos_token_ids: vec![cfg.eos_token_id],
            temperature: 0.0,
        };
        let (out_stop, stats_stop) = model.generate_with_stats(&prompt, &params_stop).unwrap();
        assert!(stats_stop.early_stopped);
        assert_eq!(out_stop.len(), 4);
        assert_eq!(out_stop, vec![cfg.eos_token_id; 4]);
        assert_eq!(stats_stop.steps_executed, 1);
        assert_eq!(stats_stop.max_steps, 16);
        assert_eq!(stats_stop.tokens_generated, 4);

        // Disabling stop_on_eos_block runs all 4 blocks.
        let params_full = GenParams {
            stop_on_eos_block: false,
            ..params_stop
        };
        let (out_full, stats_full) = model.generate_with_stats(&prompt, &params_full).unwrap();
        assert!(!stats_full.early_stopped);
        assert_eq!(out_full.len(), 16);
        assert_eq!(stats_full.steps_executed, 4);
    }

    #[test]
    fn llada_unit_sampler_never_selects_mask() {
        // MASK holds the top logit at the first, a middle and the last vocabulary index.
        for mask in [0u32, 2, 4] {
            let mut row = vec![1.0f32, 2.0, 0.5, 3.0, 1.5];
            row[mask as usize] = 50.0;
            let (best, _) = row
                .iter()
                .enumerate()
                .filter(|&(i, _)| i != mask as usize)
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap();
            let total: f32 = row
                .iter()
                .enumerate()
                .filter(|&(i, _)| i != mask as usize)
                .map(|(_, l)| l.exp())
                .sum();
            let expected = row[best].exp() / total;
            let logits = Tensor::from_vec(row, (1, 5), &Device::Cpu).unwrap();

            let (ids, conf) = sample_block_logits(&logits, 0.0, mask).unwrap();
            assert_eq!(ids, vec![best as u32]);
            assert!(
                (conf[0] - expected).abs() < 1e-5,
                "{} vs {expected}",
                conf[0]
            );

            for _ in 0..64 {
                let (ids, conf) = sample_block_logits(&logits, 2.0, mask).unwrap();
                assert_ne!(ids[0], mask);
                assert!(conf[0] > 0.0 && conf[0] <= 1.0);
            }
        }
    }

    #[test]
    fn llada_unit_mask_dominant_model_still_completes() {
        // The model predicts MASK at every position; each block must still finish unmasked.
        let (model, cfg) = synthetic_model(1, Some((62, 10.0)));
        assert_eq!(cfg.mask_token_id, 62);
        for cache_mode in [CacheMode::None, CacheMode::Prefix, CacheMode::Dual] {
            for confidence_threshold in [None, Some(0.90)] {
                for temperature in [0.0, 0.8] {
                    let params = GenParams {
                        gen_length: 8,
                        steps: 8,
                        block_length: 4,
                        cache_mode,
                        confidence_threshold,
                        stop_on_eos_block: false,
                        eos_token_ids: Vec::new(),
                        temperature,
                    };
                    let (out, stats) = model.generate_with_stats(&[1, 2, 3, 4], &params).unwrap();
                    assert_eq!(out.len(), 8);
                    assert!(
                        !out.contains(&cfg.mask_token_id),
                        "{cache_mode:?} {confidence_threshold:?} {temperature}: {out:?}"
                    );
                    assert!(stats.steps_executed <= stats.max_steps);
                }
            }
        }
    }

    #[test]
    fn llada_unit_gumbel_temperature_sampling() {
        let (model, cfg) = synthetic_model(1, None);
        let prompt = vec![1u32, 2, 3, 4];

        // Greedy (temperature 0.0) must be 100% deterministic.
        let greedy = GenParams {
            gen_length: 8,
            steps: 8,
            block_length: 4,
            cache_mode: CacheMode::Dual,
            confidence_threshold: None,
            stop_on_eos_block: false,
            eos_token_ids: Vec::new(),
            temperature: 0.0,
        };
        let a = model.generate(&prompt, &greedy).unwrap();
        let b = model.generate(&prompt, &greedy).unwrap();
        assert_eq!(a, b);

        // Positive temperature produces valid non-mask tokens in vocab range.
        let sampled = GenParams {
            temperature: 0.8,
            ..greedy
        };
        let (out, stats) = model.generate_with_stats(&prompt, &sampled).unwrap();
        assert_eq!(out.len(), 8);
        assert!(!out.contains(&cfg.mask_token_id));
        assert!(out.iter().all(|&t| (t as usize) < cfg.vocab_size));
        assert_eq!(stats.steps_executed, 8);
    }

    #[test]
    fn llada_unit_isq_model_layers() {
        let (mut model, cfg) = synthetic_model(2, None);
        let imatrix = model.imatrix_names().unwrap();
        let residuals = model.residual_tensors();
        let (layers, _mapper) = model.get_layers();
        // 1 ff_out (lm_head) + 7 linear projections per block.
        assert_eq!(layers.len(), 1 + cfg.n_layers * 7);
        assert_eq!(imatrix.len(), layers.len());
        // wte + ln_f + 2 norms per block.
        assert_eq!(residuals.len(), 2 + cfg.n_layers * 2);
    }

    // Gated: set LLADA_WEIGHTS to the local model dir. Compares against oracle tensors
    // produced by scratchpad/oracle.py. Run: `cargo test -p hanzo-engine llada_parity -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn llada_parity() {
        let dir = std::env::var("LLADA_WEIGHTS").expect("set LLADA_WEIGHTS");
        let oracle = std::env::var("LLADA_ORACLE").expect("set LLADA_ORACLE (scratchpad prefix)");
        let f32 = std::env::var("LLADA_F32").is_ok();
        let dtype = if f32 { DType::F32 } else { DType::BF16 };
        let device = best_test_device();
        println!("parity device={device:?} dtype={dtype:?}");
        let model = load_from_dir(std::path::Path::new(&dir), &device, dtype).unwrap();

        // Gate 1: single-forward logit parity. Oracle logits are computed in the same dtype
        // (bf16 on GPU) then upcast to f32; compare in f32. Threshold reflects cross-impl bf16 noise.
        let thresh = if f32 { 0.999 } else { 0.99 };
        let ids = Tensor::read_npy(format!("{oracle}_ids.npy"))
            .unwrap()
            .to_dtype(DType::U32)
            .unwrap()
            .to_device(&device)
            .unwrap();
        let ref_logits = Tensor::read_npy(format!("{oracle}_logits.npy")).unwrap();
        let logits = model
            .forward(&ids, &[0])
            .unwrap()
            .i(0)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .to_device(&Device::Cpu)
            .unwrap();
        let l = logits.dim(0).unwrap();
        let mut worst = 1.0f32;
        for pos in (l.saturating_sub(32))..l {
            let cos = cosine(&logits.i(pos).unwrap(), &ref_logits.i(pos).unwrap());
            worst = worst.min(cos);
        }
        println!("gate1 worst masked-position cosine = {worst:.6} (thresh {thresh})");
        assert!(worst > thresh, "logit cosine {worst} below {thresh}");

        // Gate 2: full greedy generation token match (exact naive reference).
        let gen: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(format!("{oracle}_gen.json")).unwrap())
                .unwrap();
        let params = GenParams {
            gen_length: gen["gen"].as_u64().unwrap() as usize,
            steps: gen["steps"].as_u64().unwrap() as usize,
            block_length: gen["block"].as_u64().unwrap() as usize,
            cache_mode: CacheMode::None,
            confidence_threshold: None,
            stop_on_eos_block: false,
            ..Default::default()
        };
        for (k, o) in gen["outs"].as_object().unwrap() {
            let prompt_ids: Vec<u32> = o["input_ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u32)
                .collect();
            let ref_toks: Vec<u32> = o["gen_tokens"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u32)
                .collect();
            let toks = model.generate(&prompt_ids, &params).unwrap();
            let matches = toks.iter().zip(&ref_toks).filter(|(a, b)| a == b).count();
            let frac = matches as f32 / ref_toks.len() as f32;
            println!(
                "gate2 prompt{k}: {matches}/{} tokens match ({frac:.2})",
                ref_toks.len()
            );
            println!("  oracle: {ref_toks:?}\n  rust:   {toks:?}");
            // Prompts 0,1 are deterministic factual (single-token answers) -> byte-exact.
            // Higher-entropy prompts diverge under bf16 confidence-tie ordering (both valid); report only.
            if k == "0" || k == "1" {
                assert_eq!(
                    toks, ref_toks,
                    "deterministic prompt{k} must match the oracle exactly"
                );
            }
        }
    }

    fn envu(k: &str, default: usize) -> usize {
        std::env::var(k)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(default)
    }

    // Coherence + throughput smoke on real weights (no oracle). Env: LLADA_WEIGHTS,
    // LLADA_GEN/LLADA_STEPS/LLADA_BLOCK, LLADA_CACHE, LLADA_THRESHOLD, LLADA_F32.
    // Run on GPU: `cargo test -p hanzo-engine --release --features metal llada_smoke -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn llada_smoke() {
        let dir = std::env::var("LLADA_WEIGHTS").expect("set LLADA_WEIGHTS");
        let dtype = if std::env::var("LLADA_F32").is_ok() {
            DType::F32
        } else {
            DType::BF16
        };
        let device = best_test_device();
        println!("device={device:?} dtype={dtype:?}");
        let model = load_from_dir(std::path::Path::new(&dir), &device, dtype).unwrap();
        let tok =
            tokenizers::Tokenizer::from_file(std::path::Path::new(&dir).join("tokenizer.json"))
                .unwrap();
        let gen = envu("LLADA_GEN", 64);
        let cache_mode = std::env::var("LLADA_CACHE")
            .ok()
            .and_then(|s| CacheMode::from_env_str(&s))
            .unwrap_or(CacheMode::Dual);
        let threshold = std::env::var("LLADA_THRESHOLD").ok().and_then(|s| {
            let trimmed = s.trim().to_ascii_lowercase();
            if matches!(trimmed.as_str(), "0" | "0.0" | "none" | "off") {
                None
            } else {
                trimmed.parse::<f32>().ok().filter(|&v| v > 0.0)
            }
        });
        let mut eos_ids = vec![model.cfg.eos_token_id];
        if let Some(eot) = tok.token_to_id("<|eot_id|>") {
            if !eos_ids.contains(&eot) {
                eos_ids.push(eot);
            }
        }
        let params = GenParams {
            gen_length: gen,
            steps: envu("LLADA_STEPS", gen),
            block_length: envu("LLADA_BLOCK", 32),
            cache_mode,
            confidence_threshold: threshold,
            stop_on_eos_block: true,
            eos_token_ids: eos_ids,
            temperature: 0.0,
        };
        println!(
            "params: gen={} steps={} block={} cache={:?} threshold={:?}",
            params.gen_length,
            params.steps,
            params.block_length,
            params.cache_mode,
            params.confidence_threshold
        );
        for q in [
            "What is the capital of France? Answer in one word.",
            "Write a haiku about the ocean.",
        ] {
            let s = format!("<|startoftext|><|start_header_id|>user<|end_header_id|>\n\n{q}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n");
            let ids: Vec<u32> = tok.encode(s, false).unwrap().get_ids().to_vec();
            let t0 = std::time::Instant::now();
            let (out, stats) = model.generate_with_stats(&ids, &params).unwrap();
            let _ = device.synchronize();
            let dt = t0.elapsed().as_secs_f32();
            let text = tok.decode(&out, true).unwrap();
            let tps = stats.tokens_generated as f32 / dt;
            println!(
                "\nPROMPT: {q}\nGEN [{dt:.2}s | {tps:.1} tok/s | steps={}/{} | {:.2} tok/step | early_stop={}]:\n{text}\n---",
                stats.steps_executed,
                stats.max_steps,
                stats.tokens_per_step,
                stats.early_stopped,
            );
        }
    }

    fn current_metal_allocated_mib(device: &Device) -> Option<f64> {
        #[cfg(feature = "metal")]
        if let Device::Metal(dev) = device {
            return Some(dev.current_allocated_size() as f64 / (1024.0 * 1024.0));
        }
        let _ = device;
        None
    }

    fn process_rss_mib() -> Option<f64> {
        let out = std::process::Command::new("ps")
            .args(["-o", "rss=", "-p", &std::process::id().to_string()])
            .output()
            .ok()?;
        let kb: f64 = String::from_utf8_lossy(&out.stdout).trim().parse().ok()?;
        Some(kb / 1024.0)
    }

    fn resolve_llada_weights_dir() -> std::path::PathBuf {
        if let Ok(dir) = std::env::var("LLADA_WEIGHTS") {
            return std::path::PathBuf::from(dir);
        }
        let home = std::env::var("HOME").expect("set LLADA_WEIGHTS or HOME");
        for repo in [
            "models--GSAI-ML--LLaDA-1.5",
            "models--GSAI-ML--LLaDA-8B-Instruct",
        ] {
            let snap_root = std::path::PathBuf::from(&home)
                .join(".cache/huggingface/hub")
                .join(repo)
                .join("snapshots");
            if let Ok(entries) = std::fs::read_dir(&snap_root) {
                for entry in entries.flatten() {
                    let p = entry.path();
                    if p.join("config.json").exists() && p.join("tokenizer.json").exists() {
                        return p;
                    }
                }
            }
        }
        panic!("LLADA_WEIGHTS not set and no cached GSAI-ML/LLaDA-1.5 snapshot found");
    }

    // 4-way + Dual benchmark matrix on real weights (e.g. GSAI-ML/LLaDA-1.5).
    // Run on Apple Silicon Metal:
    // `cargo test -p hanzo-engine --release --features metal llada_bench -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn llada_bench() {
        let dir = resolve_llada_weights_dir();
        let device = best_test_device();
        let dtype = DType::BF16;
        let gen_length = envu("LLADA_GEN", 128);
        let block_length = envu("LLADA_BLOCK", 32);

        let tok = tokenizers::Tokenizer::from_file(dir.join("tokenizer.json")).unwrap();
        let prompts: Vec<(&str, &str)> = vec![
            (
                "factual_qa",
                "What is the capital of France? Answer in one sentence.",
            ),
            (
                "arithmetic_reasoning",
                "A store sells apples for $2 each and oranges for $3 each. If you buy 4 apples and 5 oranges, how much do you spend in total? Show your work briefly.",
            ),
            (
                "coding_haiku",
                "Write a short Python function to check if a number is prime, and a 3-line haiku about it.",
            ),
        ];

        let encoded_prompts: Vec<(&str, &str, Vec<u32>)> = prompts
            .iter()
            .map(|&(name, q)| {
                let s = format!(
                    "<|startoftext|><|start_header_id|>user<|end_header_id|>\n\n{q}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
                );
                let ids: Vec<u32> = tok.encode(s, false).unwrap().get_ids().to_vec();
                (name, q, ids)
            })
            .collect();

        // Phase 1: Load BF16 model.
        let t_load_bf16 = std::time::Instant::now();
        let model_bf16 = load_from_dir(&dir, &device, dtype).unwrap();
        let _ = device.synchronize();
        let bf16_load_secs = t_load_bf16.elapsed().as_secs_f64();
        let bf16_metal_mib = current_metal_allocated_mib(&device);
        let bf16_rss_mib = process_rss_mib();

        let mut eos_ids = vec![model_bf16.cfg.eos_token_id];
        if let Some(eot) = tok.token_to_id("<|eot_id|>") {
            if !eos_ids.contains(&eot) {
                eos_ids.push(eot);
            }
        }

        // Warmup pass on Metal kernels (small 32-token generation) so kernel compilation
        // does not skew the first timed mode.
        let warmup_params = GenParams {
            gen_length: block_length,
            steps: 4,
            block_length,
            cache_mode: CacheMode::Dual,
            confidence_threshold: Some(0.90),
            stop_on_eos_block: true,
            eos_token_ids: eos_ids.clone(),
            temperature: 0.0,
        };
        let _ = model_bf16
            .generate_with_stats(&encoded_prompts[0].2, &warmup_params)
            .unwrap();
        let _ = device.synchronize();

        let bf16_modes: Vec<(&str, GenParams)> = vec![
            (
                "baseline_bf16_none",
                GenParams {
                    gen_length,
                    steps: gen_length,
                    block_length,
                    cache_mode: CacheMode::None,
                    confidence_threshold: None,
                    stop_on_eos_block: false,
                    eos_token_ids: eos_ids.clone(),
                    temperature: 0.0,
                },
            ),
            (
                "prefix_bf16_fixed",
                GenParams {
                    gen_length,
                    steps: gen_length,
                    block_length,
                    cache_mode: CacheMode::Prefix,
                    confidence_threshold: None,
                    stop_on_eos_block: true,
                    eos_token_ids: eos_ids.clone(),
                    temperature: 0.0,
                },
            ),
            (
                "dual_bf16_fixed",
                GenParams {
                    gen_length,
                    steps: gen_length,
                    block_length,
                    cache_mode: CacheMode::Dual,
                    confidence_threshold: None,
                    stop_on_eos_block: true,
                    eos_token_ids: eos_ids.clone(),
                    temperature: 0.0,
                },
            ),
            (
                "prefix_bf16_thresh_090",
                GenParams {
                    gen_length,
                    steps: gen_length,
                    block_length,
                    cache_mode: CacheMode::Prefix,
                    confidence_threshold: Some(0.90),
                    stop_on_eos_block: true,
                    eos_token_ids: eos_ids.clone(),
                    temperature: 0.0,
                },
            ),
            (
                "dual_bf16_thresh_090",
                GenParams {
                    gen_length,
                    steps: gen_length,
                    block_length,
                    cache_mode: CacheMode::Dual,
                    confidence_threshold: Some(0.90),
                    stop_on_eos_block: true,
                    eos_token_ids: eos_ids.clone(),
                    temperature: 0.0,
                },
            ),
            (
                "dual_bf16_thresh_085",
                GenParams {
                    gen_length,
                    steps: gen_length,
                    block_length,
                    cache_mode: CacheMode::Dual,
                    confidence_threshold: Some(0.85),
                    stop_on_eos_block: true,
                    eos_token_ids: eos_ids.clone(),
                    temperature: 0.0,
                },
            ),
        ];

        let mut baseline_tokens: HashMap<String, Vec<u32>> = HashMap::new();
        let mut results: Vec<serde_json::Value> = Vec::new();

        let run_suite = |model: &Model,
                         quant_label: &str,
                         modes: &[(&str, GenParams)],
                         baseline_tokens: &mut HashMap<String, Vec<u32>>,
                         results: &mut Vec<serde_json::Value>| {
            for (mode_name, params) in modes {
                for (prompt_name, _, ids) in &encoded_prompts {
                    let _ = device.synchronize();
                    let t0 = std::time::Instant::now();
                    let (out, stats) = model.generate_with_stats(ids, params).unwrap();
                    let _ = device.synchronize();
                    let wall_secs = t0.elapsed().as_secs_f64();

                    let effective_tokens = out
                        .iter()
                        .position(|t| eos_ids.contains(t))
                        .unwrap_or(out.len());
                    let text_full = tok.decode(&out[..effective_tokens], true).unwrap();
                    let preview: String = text_full.chars().take(240).collect();

                    if *mode_name == "baseline_bf16_none" {
                        baseline_tokens.insert((*prompt_name).to_string(), out.clone());
                    }

                    let (match_total_rate, match_effective_rate) =
                        if let Some(base) = baseline_tokens.get(*prompt_name) {
                            let cmp_len = out.len().min(base.len());
                            let total_matches = out
                                .iter()
                                .take(cmp_len)
                                .zip(base.iter())
                                .filter(|(a, b)| a == b)
                                .count();
                            let base_eff = base
                                .iter()
                                .position(|t| eos_ids.contains(t))
                                .unwrap_or(base.len());
                            let eff_cmp = effective_tokens.max(base_eff).max(1);
                            let eff_matches = (0..effective_tokens.min(base_eff))
                                .filter(|&i| out[i] == base[i])
                                .count();
                            (
                                total_matches as f64 / cmp_len.max(1) as f64,
                                eff_matches as f64 / eff_cmp as f64,
                            )
                        } else {
                            (1.0, 1.0)
                        };

                    let tok_per_sec_total = stats.tokens_generated as f64 / wall_secs;
                    let tok_per_sec_effective = effective_tokens as f64 / wall_secs;
                    let metal_mib = current_metal_allocated_mib(&device);
                    let rss_mib = process_rss_mib();

                    eprintln!(
                        "[{mode_name} | {prompt_name}] wall={wall_secs:.2}s steps={}/{} gen={} eff={} tok/step={:.2} tok/s_total={:.2} tok/s_eff={:.2} match={:.3} metal_mib={:?}",
                        stats.steps_executed,
                        stats.max_steps,
                        stats.tokens_generated,
                        effective_tokens,
                        stats.tokens_per_step,
                        tok_per_sec_total,
                        tok_per_sec_effective,
                        match_total_rate,
                        metal_mib.map(|v| v.round()),
                    );

                    results.push(serde_json::json!({
                        "mode": mode_name,
                        "quant": quant_label,
                        "prompt": prompt_name,
                        "prompt_tokens": ids.len(),
                        "cache_mode": stats.cache_mode,
                        "confidence_threshold": params
                            .confidence_threshold
                            .map(|t| (f64::from(t) * 100.0).round() / 100.0),
                        "stop_on_eos_block": params.stop_on_eos_block,
                        "wall_secs": (wall_secs * 1000.0).round() / 1000.0,
                        "steps_executed": stats.steps_executed,
                        "max_steps": stats.max_steps,
                        "tokens_generated": stats.tokens_generated,
                        "effective_tokens": effective_tokens,
                        "tokens_per_step": (f64::from(stats.tokens_per_step) * 100.0).round() / 100.0,
                        "tok_per_sec_total": (tok_per_sec_total * 100.0).round() / 100.0,
                        "tok_per_sec_effective": (tok_per_sec_effective * 100.0).round() / 100.0,
                        "early_stopped": stats.early_stopped,
                        "match_rate_vs_baseline": (match_total_rate * 10000.0).round() / 10000.0,
                        "effective_match_rate_vs_baseline": (match_effective_rate * 10000.0).round() / 10000.0,
                        "metal_allocated_mib": metal_mib.map(|v| (v * 10.0).round() / 10.0),
                        "process_rss_mib": rss_mib.map(|v| (v * 10.0).round() / 10.0),
                        "output_preview": preview,
                    }));
                }
            }
        };

        run_suite(
            &model_bf16,
            "BF16",
            &bf16_modes,
            &mut baseline_tokens,
            &mut results,
        );

        // Drop BF16 model to reclaim unified/Metal memory before quantizing ISQ Q4K.
        drop(model_bf16);
        let _ = device.synchronize();

        // Phase 2: Load & quantize ISQ Q4K model.
        let t_load_q4k = std::time::Instant::now();
        let model_q4k = load_from_dir_isq(&dir, &device, dtype, Some(IsqType::Q4K)).unwrap();
        let _ = device.synchronize();
        let q4k_load_secs = t_load_q4k.elapsed().as_secs_f64();
        let q4k_metal_mib = current_metal_allocated_mib(&device);
        let q4k_rss_mib = process_rss_mib();

        // Warmup Q4K Metal kernels.
        let _ = model_q4k
            .generate_with_stats(&encoded_prompts[0].2, &warmup_params)
            .unwrap();
        let _ = device.synchronize();

        let q4k_modes: Vec<(&str, GenParams)> = vec![
            (
                "prefix_q4k_thresh_090",
                GenParams {
                    gen_length,
                    steps: gen_length,
                    block_length,
                    cache_mode: CacheMode::Prefix,
                    confidence_threshold: Some(0.90),
                    stop_on_eos_block: true,
                    eos_token_ids: eos_ids.clone(),
                    temperature: 0.0,
                },
            ),
            (
                "dual_q4k_thresh_090",
                GenParams {
                    gen_length,
                    steps: gen_length,
                    block_length,
                    cache_mode: CacheMode::Dual,
                    confidence_threshold: Some(0.90),
                    stop_on_eos_block: true,
                    eos_token_ids: eos_ids.clone(),
                    temperature: 0.0,
                },
            ),
        ];

        run_suite(
            &model_q4k,
            "ISQ_Q4K",
            &q4k_modes,
            &mut baseline_tokens,
            &mut results,
        );

        let report = serde_json::json!({
            "device": format!("{device:?}"),
            "gen_length": gen_length,
            "block_length": block_length,
            "bf16_load_secs": (bf16_load_secs * 100.0).round() / 100.0,
            "bf16_metal_mib": bf16_metal_mib.map(|v| (v * 10.0).round() / 10.0),
            "bf16_rss_mib": bf16_rss_mib.map(|v| (v * 10.0).round() / 10.0),
            "q4k_load_secs": (q4k_load_secs * 100.0).round() / 100.0,
            "q4k_metal_mib": q4k_metal_mib.map(|v| (v * 10.0).round() / 10.0),
            "q4k_rss_mib": q4k_rss_mib.map(|v| (v * 10.0).round() / 10.0),
            "runs": results,
        });

        println!("LLADA_BENCH_JSON_START");
        println!("{}", serde_json::to_string_pretty(&report).unwrap());
        println!("LLADA_BENCH_JSON_END");
    }

    fn cosine(a: &Tensor, b: &Tensor) -> f32 {
        let a = a.to_vec1::<f32>().unwrap();
        let b = b.to_vec1::<f32>().unwrap();
        let dot: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
        let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
        let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
        dot / (na * nb)
    }
}
