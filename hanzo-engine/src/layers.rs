#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use std::{f32::consts::PI, ops::Mul, str::FromStr, sync::Arc};

use float8::F8E4M3;
use half::{bf16, f16};
use hanzo_ml::{
    quantized::{QMatMul, QTensor},
    Context, DType, Device, IndexOp, Result, Tensor, D,
};
use hanzo_nn::{
    BatchNorm, BatchNormConfig, Conv1d, Conv1dConfig, Conv2d, Conv2dConfig, Embedding, GroupNorm,
    LayerNorm, LayerNormConfig, Linear, Module,
};
use hanzo_quant::{
    AfqLayer, ColumnParallelLayer, Convolution, QuantMethod, QuantizedConfig, RowParallelLayer,
    ShardedVarBuilder,
};
use serde::{Deserialize, Serialize};

pub use crate::attention::Sdpa;
pub use crate::layers_masker::{CausalMaskConfig, CausalMasker};
pub use crate::layers_utils::repeat_kv;
use crate::{
    amoe::{AnyMoeTrainableLayer, MlpLayer},
    embedding_models::embedding_gemma::EmbeddingGemmaConfig,
    gguf::Content,
    models::{llama, smollm3},
    ops::SplitOp,
    vision_models::{
        gemma3::config::Gemma3TextConfig,
        gemma3n::config::Gemma3nTextConfig,
        llama4,
        mllama::{MLlamaRopeScaling, MLlamaRopeType, MLlamaTextConfig},
        phi4::Phi4MMConfig,
    },
};

pub use hanzo_quant::MatMul;

pub fn embedding(
    in_size: usize,
    out_size: usize,
    vb: ShardedVarBuilder,
    config: &Option<QuantizedConfig>,
) -> Result<Embedding> {
    // AFQ quantizes the embeddings too, unless its recipe leaves this module unquantized.
    let afq = config
        .as_ref()
        .and_then(|c| c.afq_at(&vb.prefix()))
        .filter(|_| vb.contains_tensor("scales"));
    let embeddings = if afq.is_some() {
        let afq_layer =
            AfqLayer::afq_linear_b(out_size, in_size, config.as_ref().unwrap(), false, vb)?;
        afq_layer.dequantize_w()?
    } else {
        vb.get_with_hints((in_size, out_size), "weight", Default::default())?
    };
    Ok(Embedding::new(embeddings, out_size))
}

pub fn layer_norm<C: Into<LayerNormConfig>>(
    size: usize,
    config: C,
    vb: ShardedVarBuilder,
) -> Result<LayerNorm> {
    let config = config.into();
    let weight = vb.get(size, "weight")?;
    if config.affine {
        let bias = vb.get(size, "bias")?;
        Ok(LayerNorm::new(weight, bias, config.eps))
    } else {
        Ok(LayerNorm::new_no_bias(weight, config.eps))
    }
}

pub fn batch_norm<C: Into<BatchNormConfig>>(
    num_features: usize,
    config: C,
    vb: ShardedVarBuilder,
) -> Result<BatchNorm> {
    let config = config.into();
    if config.eps < 0. {
        hanzo_ml::bail!("batch-norm eps cannot be negative {}", config.eps)
    }
    let running_mean = vb.get(num_features, "running_mean")?;
    let running_var = vb.get(num_features, "running_var")?;

    if config.affine {
        let weight = vb.get(num_features, "weight")?;
        let bias = vb.get(num_features, "bias")?;
        BatchNorm::new(
            num_features,
            running_mean,
            running_var,
            weight,
            bias,
            config.eps,
        )
    } else {
        BatchNorm::new_no_bias(num_features, running_mean, running_var, config.eps)
    }
}

pub fn group_norm(
    num_groups: usize,
    num_channels: usize,
    eps: f64,
    vb: ShardedVarBuilder,
) -> Result<GroupNorm> {
    let weight = vb.get(num_channels, "weight")?;
    let bias = vb.get(num_channels, "bias")?;
    GroupNorm::new(weight, bias, num_channels, num_groups, eps)
}

pub fn conv2d(
    in_channels: usize,
    out_channels: usize,
    kernel_size: usize,
    cfg: Conv2dConfig,
    vb: ShardedVarBuilder,
) -> Result<Conv2d> {
    let ws = vb.get(
        (
            out_channels,
            in_channels / cfg.groups,
            kernel_size,
            kernel_size,
        ),
        "weight",
    )?;
    let bs = vb.get(out_channels, "bias")?;
    Ok(Conv2d::new(ws, Some(bs), cfg))
}

pub fn conv2d_no_bias(
    in_channels: usize,
    out_channels: usize,
    kernel_size: usize,
    cfg: Conv2dConfig,
    vb: ShardedVarBuilder,
) -> Result<Conv2d> {
    let ws = vb.get(
        (
            out_channels,
            in_channels / cfg.groups,
            kernel_size,
            kernel_size,
        ),
        "weight",
    )?;
    Ok(Conv2d::new(ws, None, cfg))
}

pub fn conv1d(
    in_channels: usize,
    out_channels: usize,
    kernel_size: usize,
    cfg: Conv1dConfig,
    vb: ShardedVarBuilder,
) -> Result<Conv1d> {
    let ws = vb.get(
        (out_channels, in_channels / cfg.groups, kernel_size),
        "weight",
    )?;
    let bs = vb.get(out_channels, "bias")?;
    Ok(Conv1d::new(ws, Some(bs), cfg))
}

pub fn conv1d_no_bias(
    in_channels: usize,
    out_channels: usize,
    kernel_size: usize,
    cfg: Conv1dConfig,
    vb: ShardedVarBuilder,
) -> Result<Conv1d> {
    let ws = vb.get(
        (out_channels, in_channels / cfg.groups, kernel_size),
        "weight",
    )?;
    Ok(Conv1d::new(ws, None, cfg))
}

pub fn linear(in_dim: usize, out_dim: usize, vb: ShardedVarBuilder) -> Result<Linear> {
    let ws = vb.get((out_dim, in_dim), "weight")?;
    let bs = vb.get(out_dim, "bias")?;
    Ok(Linear::new(ws, Some(bs)))
}

pub fn linear_no_bias(in_dim: usize, out_dim: usize, vb: ShardedVarBuilder) -> Result<Linear> {
    let ws = vb.get((out_dim, in_dim), "weight")?;
    Ok(Linear::new(ws, None))
}

pub fn linear_b(
    in_dim: usize,
    out_dim: usize,
    bias: bool,
    vb: ShardedVarBuilder,
) -> Result<Linear> {
    if bias {
        linear(in_dim, out_dim, vb)
    } else {
        linear_no_bias(in_dim, out_dim, vb)
    }
}

#[derive(Debug, Clone)]
pub struct RmsNorm {
    eps: f64,
    weight: Tensor,
}

impl RmsNorm {
    pub fn new(size: usize, eps: f64, vb: ShardedVarBuilder) -> Result<Self> {
        let w = vb.get(size, "weight")?;
        Ok(Self { eps, weight: w })
    }

    /// Gemma uses weight + 1.0
    #[deprecated(
        note = "Use GemmaRmsNorm::new() instead, which handles UQFF serialization correctly"
    )]
    pub fn new_gemma(size: usize, eps: f64, vb: ShardedVarBuilder) -> Result<Self> {
        let w = vb.get(size, "weight")?;
        let w = (w + 1.0)?;
        Ok(Self { eps, weight: w })
    }

    /// Gemma 3n uses weight
    pub fn new_gemma_3n(
        size: usize,
        eps: f64,
        with_scale: bool,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let w = if with_scale {
            vb.get(size, "weight")?
        } else {
            Tensor::ones(size, vb.dtype(), vb.device())?
        };
        Ok(Self { eps, weight: w })
    }

    /// Gemma uses weight + 1.0. Undo for UQFF generation.
    #[deprecated(note = "Use GemmaRmsNorm instead, which handles UQFF serialization automatically")]
    pub fn undo_gemma(&self) -> Result<Self> {
        Ok(Self {
            eps: self.eps,
            weight: (&self.weight - 1.0)?,
        })
    }

    pub fn from_w(w: Tensor, eps: f64) -> Result<Self> {
        Ok(Self { eps, weight: w })
    }

    pub fn weight(&self) -> &Tensor {
        &self.weight
    }

    pub fn eps(&self) -> f64 {
        self.eps
    }

    pub fn forward_residual(&self, x: &Tensor, residual: &Tensor) -> Result<Tensor> {
        rms_norm_forward_residual(x, residual, &self.weight, self.eps, None)
    }

    pub fn forward_residual_scaled(
        &self,
        x: &Tensor,
        residual: &Tensor,
        scale: &Tensor,
    ) -> Result<Tensor> {
        rms_norm_forward_residual(x, residual, &self.weight, self.eps, Some(scale))
    }

    pub fn forward_residual_then_rms_norm(
        &self,
        x: &Tensor,
        residual: &Tensor,
        next_norm: &Self,
    ) -> Result<(Tensor, Tensor)> {
        rms_norm_forward_residual_then_rms_norm(
            x,
            residual,
            &self.weight,
            self.eps,
            None,
            &next_norm.weight,
            next_norm.eps,
        )
    }

    pub fn forward_residual_scaled_then_rms_norm(
        &self,
        x: &Tensor,
        residual: &Tensor,
        scale: &Tensor,
        next_norm: &Self,
    ) -> Result<(Tensor, Tensor)> {
        rms_norm_forward_residual_then_rms_norm(
            x,
            residual,
            &self.weight,
            self.eps,
            Some(scale),
            &next_norm.weight,
            next_norm.eps,
        )
    }
}

impl Module for RmsNorm {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        hanzo_nn::ops::rms_norm(&x.contiguous()?, &self.weight, self.eps as f32)
    }
}

fn rms_norm_forward_residual(
    x: &Tensor,
    residual: &Tensor,
    weight: &Tensor,
    eps: f64,
    scale: Option<&Tensor>,
) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    if x.device().is_cuda()
        && residual.device().same_device(x.device())
        && weight.device().same_device(x.device())
        && scale.is_none_or(|scale| scale.device().same_device(x.device()))
        && x.dtype() == residual.dtype()
        && x.dtype() == weight.dtype()
        && scale.is_none_or(|scale| scale.dtype() == x.dtype())
        && matches!(x.dtype(), DType::BF16 | DType::F16 | DType::F32)
    {
        return crate::ops::cuda_rms_norm_residual(x, residual, weight, scale, eps as f32);
    }

    #[cfg(feature = "metal")]
    if x.device().is_metal()
        && residual.device().same_device(x.device())
        && weight.device().same_device(x.device())
        && scale.is_none_or(|scale| scale.device().same_device(x.device()))
        && x.dtype() == residual.dtype()
        && x.dtype() == weight.dtype()
        && scale.is_none_or(|scale| scale.dtype() == x.dtype())
        && matches!(x.dtype(), DType::BF16 | DType::F16 | DType::F32)
    {
        if let Some(out) =
            crate::ops::metal_rms_norm_residual(x, residual, weight, scale, eps as f32)?
        {
            return Ok(out);
        }
    }

    let normed = hanzo_nn::ops::rms_norm(&x.contiguous()?, weight, eps as f32)?;
    let out = (residual + normed)?;
    if let Some(scale) = scale {
        out.broadcast_mul(scale)
    } else {
        Ok(out)
    }
}

fn rms_norm_forward_residual_then_rms_norm(
    x: &Tensor,
    residual: &Tensor,
    residual_weight: &Tensor,
    residual_eps: f64,
    scale: Option<&Tensor>,
    norm_weight: &Tensor,
    norm_eps: f64,
) -> Result<(Tensor, Tensor)> {
    #[cfg(feature = "cuda")]
    if x.device().is_cuda()
        && residual.device().same_device(x.device())
        && residual_weight.device().same_device(x.device())
        && norm_weight.device().same_device(x.device())
        && scale.is_none_or(|scale| scale.device().same_device(x.device()))
        && x.dtype() == residual.dtype()
        && x.dtype() == residual_weight.dtype()
        && x.dtype() == norm_weight.dtype()
        && scale.is_none_or(|scale| scale.dtype() == x.dtype())
        && matches!(x.dtype(), DType::BF16 | DType::F16 | DType::F32)
    {
        return crate::ops::cuda_rms_norm_residual_then_rms_norm(
            x,
            residual,
            residual_weight,
            scale,
            norm_weight,
            residual_eps as f32,
            norm_eps as f32,
        );
    }

    let xs = rms_norm_forward_residual(x, residual, residual_weight, residual_eps, scale)?;
    let normed = hanzo_nn::ops::rms_norm(&xs.contiguous()?, norm_weight, norm_eps as f32)?;
    Ok((xs, normed))
}

/// Gemma-style RmsNorm that adds +1.0 to the weight during initialization.
///
/// Unlike using `RmsNorm::new_gemma()`, this type stores the original checkpoint
/// weight separately, ensuring that UQFF serialization (via `ToTensors`) always
/// returns the un-offset weight. This prevents the double-addition bug where
/// `new_gemma` would add +1.0 on both write and read.
#[derive(Debug, Clone)]
pub struct GemmaRmsNorm {
    eps: f64,
    original_weight: Tensor,
    weight: Tensor,
}

impl GemmaRmsNorm {
    pub fn new(size: usize, eps: f64, vb: ShardedVarBuilder) -> Result<Self> {
        Self::new_with_offset(size, eps, true, vb)
    }

    /// Load a Gemma/Qwen3.5 RMSNorm weight, optionally adding `+1.0`.
    /// Pre-sanitized MLX checkpoints already fold `+1.0` into the stored weight,
    /// so callers pass `add_unit_offset = false` when loading MLX-sanitized weights.
    pub fn new_with_offset(
        size: usize,
        eps: f64,
        add_unit_offset: bool,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let original_weight = vb.get(size, "weight")?;
        let weight = if add_unit_offset {
            (&original_weight + 1.0)?
        } else {
            original_weight.clone()
        };
        Ok(Self {
            eps,
            original_weight,
            weight,
        })
    }

    pub fn weight(&self) -> &Tensor {
        &self.weight
    }

    pub fn original_weight(&self) -> &Tensor {
        &self.original_weight
    }

    pub fn eps(&self) -> f64 {
        self.eps
    }

    pub fn forward_residual(&self, x: &Tensor, residual: &Tensor) -> Result<Tensor> {
        rms_norm_forward_residual(x, residual, &self.weight, self.eps, None)
    }

    pub fn forward_residual_scaled(
        &self,
        x: &Tensor,
        residual: &Tensor,
        scale: &Tensor,
    ) -> Result<Tensor> {
        rms_norm_forward_residual(x, residual, &self.weight, self.eps, Some(scale))
    }

    pub fn forward_residual_then_rms_norm(
        &self,
        x: &Tensor,
        residual: &Tensor,
        next_norm: &Self,
    ) -> Result<(Tensor, Tensor)> {
        rms_norm_forward_residual_then_rms_norm(
            x,
            residual,
            &self.weight,
            self.eps,
            None,
            &next_norm.weight,
            next_norm.eps,
        )
    }

    pub fn forward_residual_scaled_then_rms_norm(
        &self,
        x: &Tensor,
        residual: &Tensor,
        scale: &Tensor,
        next_norm: &Self,
    ) -> Result<(Tensor, Tensor)> {
        rms_norm_forward_residual_then_rms_norm(
            x,
            residual,
            &self.weight,
            self.eps,
            Some(scale),
            &next_norm.weight,
            next_norm.eps,
        )
    }
}

impl Module for GemmaRmsNorm {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        hanzo_nn::ops::rms_norm(&x.contiguous()?, &self.weight, self.eps as f32)
    }
}

#[derive(Debug, Clone)]
pub struct F32RmsNorm {
    w: Tensor,
    eps: f64,
}

impl F32RmsNorm {
    pub fn new(size: usize, eps: f64, vb: ShardedVarBuilder) -> Result<Self> {
        Ok(Self {
            w: vb.get((size,), "weight")?,
            eps,
        })
    }

    pub fn weight(&self) -> &Tensor {
        &self.w
    }
}

impl Module for F32RmsNorm {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let initial_type = xs.dtype();
        let mut xs = xs.to_dtype(DType::F32)?;
        // Square via multiply, not powf(2): CUDA powf(x,2) is exp(2*log(x)) -> NaN for x<0.
        let var = xs.sqr()?.mean_keepdim(D::Minus1)?;
        xs = xs.broadcast_mul(&(&var + self.eps)?.recip()?.sqrt()?)?;
        xs.to_dtype(initial_type)?.broadcast_mul(&self.w)
    }
}

#[derive(Debug, Clone)]
pub struct QRmsNorm {
    eps: f64,
    weight: Tensor,
}

impl QRmsNorm {
    pub fn new(scale: QTensor, eps: f32) -> Result<Self> {
        Self::new_dtype(scale, eps, DType::F32)
    }

    /// Holds the norm weight in `dtype` (the model compute dtype) rather than F32. Matching the
    /// activation dtype lets `rms_norm` skip the per-forward weight cast and, for q/k norms, lets the
    /// fused CUDA `qk_rms_norm_rope` kernel accept the weight (it bails on a dtype mismatch), which
    /// removes the unfused rope path's transpose/contiguous copies.
    pub fn new_dtype(scale: QTensor, eps: f32, dtype: DType) -> Result<Self> {
        let weight = scale.dequantize(&scale.device())?.to_dtype(dtype)?;
        Ok(Self {
            eps: eps as f64,
            weight,
        })
    }

    /// The norm with `weight` as given (e.g. a checkpoint's Gemma `1 + w`, formed in f32).
    pub fn from_weight(weight: Tensor, eps: f64) -> Self {
        Self { eps, weight }
    }

    pub fn weight(&self) -> &Tensor {
        &self.weight
    }

    pub fn eps(&self) -> f64 {
        self.eps
    }

    pub fn mul_weight(&self, factor: &Tensor) -> Result<Self> {
        let factor = if factor.dtype() == self.weight.dtype() {
            factor.clone()
        } else {
            factor.to_dtype(self.weight.dtype())?
        };
        Ok(Self {
            eps: self.eps,
            weight: (&self.weight * &factor)?,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        hanzo_nn::ops::rms_norm(&x.contiguous()?, &self.weight, self.eps as f32)
    }

    /// Fused (x + residual) then rmsnorm: returns (sum, normed) where sum = x + residual is the new
    /// residual-stream value and normed = rmsnorm(sum) * weight. One ROCm launch (`add_rmsnorm`) vs a
    /// separate add + rmsnorm; bit-identical to the fallback below on any other backend/dtype.
    pub fn forward_of_sum(&self, x: &Tensor, residual: &Tensor) -> Result<(Tensor, Tensor)> {
        #[cfg(feature = "rocm")]
        if let Some(out) =
            crate::ops::rocm_rms_norm_of_sum(x, residual, &self.weight, self.eps as f32)?
        {
            return Ok(out);
        }
        #[cfg(feature = "cuda")]
        if let Some(out) =
            crate::ops::cuda_rms_norm_of_sum(x, residual, &self.weight, self.eps as f32)?
        {
            return Ok(out);
        }
        #[cfg(feature = "vulkan")]
        if let Some(out) =
            crate::ops::vulkan_rms_norm_of_sum(x, residual, &self.weight, self.eps as f32)?
        {
            return Ok(out);
        }
        let sum = (x + residual)?;
        let normed = hanzo_nn::ops::rms_norm(&sum.contiguous()?, &self.weight, self.eps as f32)?;
        Ok((sum, normed))
    }
}

/// RoPE supporting LongRope
#[derive(Debug, Clone)]
pub struct PhiRotaryEmbedding {
    short_sin: Tensor,
    short_cos: Tensor,
    long_cos: Option<Tensor>,
    long_sin: Option<Tensor>,
    original_max_position_embeddings: usize,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum ScaledRopeType {
    #[serde(alias = "su")]
    #[serde(alias = "longrope")]
    Su,
    #[serde(alias = "yarn")]
    Yarn,
    #[serde(alias = "dynamic")]
    Dynamic,
    #[serde(alias = "linear")]
    Linear,
}

impl FromStr for ScaledRopeType {
    type Err = hanzo_ml::Error;
    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s {
            "su" | "longrope" => Ok(Self::Su),
            "yarn" => Ok(Self::Yarn),
            "linear" => Ok(Self::Linear),
            "dynamic" => Ok(Self::Dynamic),
            _ => Err(hanzo_ml::Error::Msg(
                "Expected either `su` or `yarn` scaled RoPE type.".to_string(),
            )),
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(untagged)]
pub enum PhiRopeScalingConfig {
    Classic {
        short_factor: Vec<f64>,
        long_factor: Vec<f64>,
        #[serde(rename = "type")]
        scaling_type: ScaledRopeType,
    },
    Scaled {
        short_factor: Vec<f64>,
        long_factor: Vec<f64>,
        #[serde(rename = "type")]
        scaling_type: ScaledRopeType,
        long_mscale: f64,
        short_mscale: f64,
    },
}

pub struct PhiRopeConfig {
    pub rope_scaling: Option<PhiRopeScalingConfig>,
    pub max_position_embeddings: usize,
    pub original_max_position_embeddings: usize,
    pub rope_theta: f64,
    pub head_dim: usize,
    pub partial_rotary_factor: Option<f64>,
}

impl PhiRotaryEmbedding {
    fn new_classic_scaled(
        short_factor: &[f64],
        long_factor: &[f64],
        scaling_type: &ScaledRopeType,
        cfg: &PhiRopeConfig,
        dtype: DType,
        dev: &Device,
    ) -> Result<Self> {
        let max_seq_len = cfg.max_position_embeddings;
        let dim = (cfg.head_dim as f64 * cfg.partial_rotary_factor.unwrap_or(1.)) as usize;

        // Calculate scale
        let scale =
            cfg.max_position_embeddings as f64 / cfg.original_max_position_embeddings as f64;
        let scaling_factor = if scale <= 1.0 {
            1.0
        } else {
            match scaling_type {
                ScaledRopeType::Su => {
                    (1.0 + scale.ln() / (cfg.original_max_position_embeddings as f64).ln()).sqrt()
                }
                ScaledRopeType::Yarn => 0.1 * scale.ln() + 1.0,
                _ => hanzo_ml::bail!("Expected either `su` or `yarn` RoPE"),
            }
        };

        // Calculate inv freqs for short, long
        let inv_freq_long = (0..dim)
            .step_by(2)
            .enumerate()
            .map(|(k, i)| {
                (1f64 / (long_factor[k] * cfg.rope_theta.powf(i as f64 / dim as f64))) as f32
            })
            .collect::<Vec<_>>();
        let inv_freq_short = (0..dim)
            .step_by(2)
            .enumerate()
            .map(|(k, i)| {
                (1f64 / (short_factor[k] * cfg.rope_theta.powf(i as f64 / dim as f64))) as f32
            })
            .collect::<Vec<_>>();
        let inv_freq_len = inv_freq_long.len();

        let t = Tensor::arange(0u32, max_seq_len as u32, dev)?
            .to_dtype(DType::F32)?
            .reshape((max_seq_len, 1))?;

        // Calculate sin,cos for long
        let inv_freq_long = Tensor::from_vec(inv_freq_long, (1, inv_freq_len), dev)?;
        let freqs_long = t.matmul(&inv_freq_long)?;
        let long_sin = freqs_long.sin()?.mul(scaling_factor)?.to_dtype(dtype)?;
        let long_cos = freqs_long.cos()?.mul(scaling_factor)?.to_dtype(dtype)?;

        // Calculate sin,cos for short
        let inv_freq_short =
            Tensor::from_vec(inv_freq_short, (1, inv_freq_len), dev)?.to_dtype(DType::F32)?;
        let freqs_short = t.matmul(&inv_freq_short)?;
        let short_sin = freqs_short.sin()?.mul(scaling_factor)?.to_dtype(dtype)?;
        let short_cos = freqs_short.cos()?.mul(scaling_factor)?.to_dtype(dtype)?;

        Ok(Self {
            short_cos,
            short_sin,
            long_cos: Some(long_cos),
            long_sin: Some(long_sin),
            original_max_position_embeddings: cfg.original_max_position_embeddings,
        })
    }

    fn new_unscaled(cfg: &PhiRopeConfig, dtype: DType, dev: &Device) -> Result<Self> {
        let max_seq_len = cfg.max_position_embeddings;
        let dim = (cfg.head_dim as f64 * cfg.partial_rotary_factor.unwrap_or(1.)) as usize;

        let inv_freq: Vec<_> = (0..dim)
            .step_by(2)
            .map(|i| 1f32 / cfg.rope_theta.powf(i as f64 / dim as f64) as f32)
            .collect();
        let inv_freq_len = inv_freq.len();
        let inv_freq = Tensor::from_vec(inv_freq, (1, inv_freq_len), dev)?;
        let t = Tensor::arange(0u32, max_seq_len as u32, dev)?
            .to_dtype(DType::F32)?
            .reshape((max_seq_len, 1))?;
        let freqs = t.matmul(&inv_freq)?;
        let sin = freqs.sin()?.to_dtype(dtype)?;
        let cos = freqs.cos()?.to_dtype(dtype)?;
        Ok(Self {
            short_cos: cos,
            short_sin: sin,
            long_cos: None,
            long_sin: None,
            original_max_position_embeddings: cfg.original_max_position_embeddings,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn new_scaled(
        short_factor: &[f64],
        long_factor: &[f64],
        scaling_type: &ScaledRopeType,
        long_mscale: f64,
        short_mscale: f64,
        cfg: &PhiRopeConfig,
        dtype: DType,
        dev: &Device,
    ) -> Result<Self> {
        let max_seq_len = cfg.max_position_embeddings;
        let dim = (cfg.head_dim as f64 * cfg.partial_rotary_factor.unwrap_or(1.)) as usize;

        if !matches!(scaling_type, ScaledRopeType::Su) {
            hanzo_ml::bail!("Scaled Phi3 RoPE (non-classic scaled, with mscales) must have type `su`/`longrope`.");
        }

        if short_factor.len() != dim / 2 {
            hanzo_ml::bail!(
                "Misaligned length {}, expected {} for `su`/`longrope` short rescale factors",
                short_factor.len(),
                dim / 2
            );
        }
        if long_factor.len() != dim / 2 {
            hanzo_ml::bail!(
                "Misaligned length {}, expected {} for `su`/`longrope` long rescale factors",
                long_factor.len(),
                dim / 2
            );
        }

        // Short cos/sin
        let inv_freq_short: Vec<_> = (0..dim)
            .step_by(2)
            .enumerate()
            .map(|(k, i)| {
                1f32 / (short_factor[k] * cfg.rope_theta.powf(i as f64 / dim as f64)) as f32
            })
            .collect();
        let inv_freq_len_short = inv_freq_short.len();
        let inv_freq_short = Tensor::from_vec(inv_freq_short, (1, inv_freq_len_short), dev)?;
        let t_short = Tensor::arange(0u32, max_seq_len as u32, dev)?
            .to_dtype(DType::F32)?
            .reshape((max_seq_len, 1))?;
        let freqs_short = t_short.matmul(&inv_freq_short)?;
        let sin_short = (freqs_short.sin()?.to_dtype(dtype)? * short_mscale)?;
        let cos_short = (freqs_short.cos()?.to_dtype(dtype)? * short_mscale)?;

        // Long cos/sin
        let inv_freq_long: Vec<_> = (0..dim)
            .step_by(2)
            .enumerate()
            .map(|(k, i)| {
                1f32 / (long_factor[k] * cfg.rope_theta.powf(i as f64 / dim as f64)) as f32
            })
            .collect();
        let inv_freq_len_long = inv_freq_long.len();
        let inv_freq_long = Tensor::from_vec(inv_freq_long, (1, inv_freq_len_long), dev)?;
        let t_long = Tensor::arange(0u32, max_seq_len as u32, dev)?
            .to_dtype(DType::F32)?
            .reshape((max_seq_len, 1))?;
        let freqs_long = t_long.matmul(&inv_freq_long)?;
        let sin_long = (freqs_long.sin()?.to_dtype(dtype)? * long_mscale)?;
        let cos_long = (freqs_long.cos()?.to_dtype(dtype)? * long_mscale)?;
        Ok(Self {
            short_cos: cos_short,
            short_sin: sin_short,
            long_cos: Some(cos_long),
            long_sin: Some(sin_long),
            original_max_position_embeddings: cfg.original_max_position_embeddings,
        })
    }

    pub fn new(dtype: DType, cfg: impl Into<PhiRopeConfig>, dev: &Device) -> Result<Self> {
        let cfg: PhiRopeConfig = cfg.into();

        match &cfg.rope_scaling {
            Some(PhiRopeScalingConfig::Classic {
                short_factor,
                long_factor,
                scaling_type,
            }) => {
                Self::new_classic_scaled(short_factor, long_factor, scaling_type, &cfg, dtype, dev)
            }

            Some(PhiRopeScalingConfig::Scaled {
                short_factor,
                long_factor,
                scaling_type,
                long_mscale,
                short_mscale,
            }) => Self::new_scaled(
                short_factor,
                long_factor,
                scaling_type,
                *long_mscale,
                *short_mscale,
                &cfg,
                dtype,
                dev,
            ),

            None => Self::new_unscaled(&cfg, dtype, dev),
        }
    }

    /// Returns (sin, cos) taking into account LongRope
    fn get_long_or_short_sin_cos(&self, position_ids: &[usize]) -> (&Tensor, &Tensor) {
        if self.long_cos.is_none() {
            return (&self.short_sin, &self.short_cos);
        }
        let seq_len = position_ids.iter().max().unwrap() + 1;
        if seq_len > self.original_max_position_embeddings {
            (
                self.long_sin.as_ref().unwrap(),
                self.long_cos.as_ref().unwrap(),
            )
        } else {
            (&self.short_sin, &self.short_cos)
        }
    }

    pub fn forward(
        &self,
        q: &Tensor,
        k: &Tensor,
        seqlen_offsets: &[usize],
        position_ids: &[usize],
    ) -> Result<(Tensor, Tensor)> {
        let (sin, cos) = self.get_long_or_short_sin_cos(position_ids);
        let (batch, _, seq_len, _) = q.dims4()?;
        let (cos, sin) = selected_rope_cache(cos, sin, batch, seq_len, seqlen_offsets)?;
        apply_rotary_selected_qk(q, k, &cos, &sin, true)
    }

    pub fn forward_positions(
        &self,
        q: &Tensor,
        k: &Tensor,
        positions: &Tensor,
        position_ids: &[usize],
    ) -> Result<(Tensor, Tensor)> {
        let (sin, cos) = self.get_long_or_short_sin_cos(position_ids);
        apply_rotary_positions_qk(q, k, cos, sin, positions, true)
    }
}

/// RoPE for Llama3
#[derive(Debug, Clone)]
pub struct Llama3RotaryEmbedding(RotaryEmbedding);

#[derive(Debug, Clone, Deserialize, Serialize, Default)]
pub enum Llama3RopeType {
    #[serde(rename = "llama3")]
    Llama3,
    #[serde(rename = "linear")]
    Linear,
    #[default]
    #[serde(rename = "default")]
    Default,
}

#[derive(Debug, Clone, Deserialize, Serialize, Default)]
pub struct Llama3RopeConfig {
    pub factor: f32,
    pub low_freq_factor: Option<f32>,
    pub high_freq_factor: Option<f32>,
    pub original_max_position_embeddings: Option<usize>,
    pub rope_type: Llama3RopeType,
}

fn calculate_default_inv_freq(cfg: &llama::Config) -> Vec<f32> {
    let head_dim = cfg.hidden_size / cfg.num_attention_heads;
    (0..head_dim)
        .step_by(2)
        .map(|i| 1f32 / cfg.rope_theta.powf(i as f32 / head_dim as f32))
        .collect()
}

fn calculate_default_inv_freq_llama4(cfg: &llama4::TextConfig) -> Vec<f32> {
    let head_dim = cfg.hidden_size / cfg.num_attention_heads;
    (0..head_dim)
        .step_by(2)
        .map(|i| 1f32 / cfg.rope_theta.powf(i as f32 / head_dim as f32))
        .collect()
}

// https://github.com/huggingface/transformers/blob/1392a6867f40a55dfabaf306745c67627598b1af/src/transformers/modeling_rope_utils.py#L298
impl Llama3RotaryEmbedding {
    pub fn new_llama3(
        dtype: DType,
        cfg: &llama::Config,
        dev: &Device,
        is_gpt_neox: bool,
    ) -> Result<Self> {
        match &cfg.rope_scaling {
            None
            | Some(Llama3RopeConfig {
                rope_type: Llama3RopeType::Default,
                ..
            }) => Ok(Self(RotaryEmbedding::new(
                cfg.rope_theta,
                cfg.hidden_size / cfg.num_attention_heads,
                cfg.max_position_embeddings,
                dev,
                is_gpt_neox,
                dtype,
            )?)),
            Some(Llama3RopeConfig {
                rope_type: Llama3RopeType::Llama3,
                factor,
                low_freq_factor,
                high_freq_factor,
                original_max_position_embeddings,
            }) => {
                let low_freq_factor = low_freq_factor.context("low_freq_factor is required")?;
                let high_freq_factor = high_freq_factor.context("high_freq_factor is required")?;
                let original_max_position_embeddings = original_max_position_embeddings
                    .context("original_max_position_embeddings is required")?;

                let low_freq_wavelen = original_max_position_embeddings as f32 / low_freq_factor;
                let high_freq_wavelen = original_max_position_embeddings as f32 / high_freq_factor;

                let inv_freq = calculate_default_inv_freq(cfg)
                    .into_iter()
                    .map(|freq| {
                        let wavelen = 2. * PI / freq;
                        if wavelen < high_freq_wavelen {
                            freq
                        } else if wavelen > low_freq_wavelen {
                            freq / *factor
                        } else {
                            let smooth = (original_max_position_embeddings as f32 / wavelen
                                - low_freq_factor)
                                / (high_freq_factor - low_freq_factor);
                            (1. - smooth) * freq / *factor + smooth * freq
                        }
                    })
                    .collect::<Vec<_>>();
                let inv_freq_len = inv_freq.len();
                let inv_freq = Tensor::from_vec(inv_freq, (1, inv_freq_len), dev)?;
                let t = Tensor::arange(0u32, cfg.max_position_embeddings as u32, dev)?
                    .to_dtype(DType::F32)?
                    .reshape((cfg.max_position_embeddings, 1))?;
                let freqs = t.matmul(&inv_freq)?;
                let sin = freqs.sin()?.to_dtype(dtype)?;
                let cos = freqs.cos()?.to_dtype(dtype)?;
                Ok(Self(RotaryEmbedding {
                    sin,
                    cos,
                    is_gpt_neox,
                }))
            }
            Some(Llama3RopeConfig {
                rope_type: Llama3RopeType::Linear,
                factor,
                ..
            }) => {
                let inv_freq_vec = calculate_default_inv_freq(cfg)
                    .into_iter()
                    .map(|freq| freq / *factor)
                    .collect::<Vec<_>>();
                let inv_freq_len = inv_freq_vec.len();
                let inv_freq = Tensor::from_vec(inv_freq_vec, (1, inv_freq_len), dev)?;
                let t = Tensor::arange(0u32, cfg.max_position_embeddings as u32, dev)?
                    .to_dtype(DType::F32)?
                    .reshape((cfg.max_position_embeddings, 1))?;
                let freqs = t.matmul(&inv_freq)?;
                let sin = freqs.sin()?.to_dtype(dtype)?;
                let cos = freqs.cos()?.to_dtype(dtype)?;
                Ok(Self(RotaryEmbedding {
                    sin,
                    cos,
                    is_gpt_neox,
                }))
            }
        }
    }

    pub fn new_llama4(
        dtype: DType,
        cfg: &llama4::TextConfig,
        dev: &Device,
        is_gpt_neox: bool,
    ) -> Result<Self> {
        match &cfg.rope_scaling {
            None
            | Some(Llama3RopeConfig {
                rope_type: Llama3RopeType::Default,
                ..
            }) => Ok(Self(RotaryEmbedding::new(
                cfg.rope_theta,
                cfg.hidden_size / cfg.num_attention_heads,
                cfg.max_position_embeddings,
                dev,
                is_gpt_neox,
                dtype,
            )?)),
            Some(Llama3RopeConfig {
                rope_type: Llama3RopeType::Llama3,
                factor,
                low_freq_factor,
                high_freq_factor,
                original_max_position_embeddings,
            }) => {
                let low_freq_factor = low_freq_factor.context("low_freq_factor is required")?;
                let high_freq_factor = high_freq_factor.context("high_freq_factor is required")?;
                let original_max_position_embeddings = original_max_position_embeddings
                    .context("original_max_position_embeddings is required")?;

                let low_freq_wavelen = original_max_position_embeddings as f32 / low_freq_factor;
                let high_freq_wavelen = original_max_position_embeddings as f32 / high_freq_factor;

                let inv_freq = calculate_default_inv_freq_llama4(cfg)
                    .into_iter()
                    .map(|freq| {
                        let wavelen = 2. * PI / freq;
                        if wavelen < high_freq_wavelen {
                            freq
                        } else if wavelen > low_freq_wavelen {
                            freq / *factor
                        } else {
                            let smooth = (original_max_position_embeddings as f32 / wavelen
                                - low_freq_factor)
                                / (high_freq_factor - low_freq_factor);
                            (1. - smooth) * freq / *factor + smooth * freq
                        }
                    })
                    .collect::<Vec<_>>();
                let inv_freq_len = inv_freq.len();
                let inv_freq = Tensor::from_vec(inv_freq, (1, inv_freq_len), dev)?;
                let t = Tensor::arange(0u32, cfg.max_position_embeddings as u32, dev)?
                    .to_dtype(DType::F32)?
                    .reshape((cfg.max_position_embeddings, 1))?;
                let freqs = t.matmul(&inv_freq)?;
                let sin = freqs.sin()?.to_dtype(dtype)?;
                let cos = freqs.cos()?.to_dtype(dtype)?;
                Ok(Self(RotaryEmbedding {
                    sin,
                    cos,
                    is_gpt_neox,
                }))
            }
            Some(Llama3RopeConfig {
                rope_type: Llama3RopeType::Linear,
                factor,
                ..
            }) => {
                let inv_freq_vec = calculate_default_inv_freq_llama4(cfg)
                    .into_iter()
                    .map(|freq| freq / *factor)
                    .collect::<Vec<_>>();
                let inv_freq_len = inv_freq_vec.len();
                let inv_freq = Tensor::from_vec(inv_freq_vec, (1, inv_freq_len), dev)?;
                let t = Tensor::arange(0u32, cfg.max_position_embeddings as u32, dev)?
                    .to_dtype(DType::F32)?
                    .reshape((cfg.max_position_embeddings, 1))?;
                let freqs = t.matmul(&inv_freq)?;
                let sin = freqs.sin()?.to_dtype(dtype)?;
                let cos = freqs.cos()?.to_dtype(dtype)?;
                Ok(Self(RotaryEmbedding {
                    sin,
                    cos,
                    is_gpt_neox,
                }))
            }
        }
    }

    pub fn new_mllama3(
        dtype: DType,
        cfg: &MLlamaTextConfig,
        dev: &Device,
        is_gpt_neox: bool,
    ) -> Result<Self> {
        match &cfg.rope_scaling {
            None
            | Some(MLlamaRopeScaling {
                rope_type: MLlamaRopeType::Default,
                ..
            }) => Ok(Self(RotaryEmbedding::new(
                cfg.rope_theta,
                cfg.hidden_size / cfg.num_attention_heads,
                cfg.max_position_embeddings,
                dev,
                is_gpt_neox,
                dtype,
            )?)),
            Some(MLlamaRopeScaling {
                rope_type: MLlamaRopeType::Llama3,
                original_max_position_embeddings,
                factor,
                attention_factor: _,
                beta_fast: _,
                beta_slow: _,
                short_factor: _,
                long_factor: _,
                low_freq_factor,
                high_freq_factor,
            }) => {
                let factor = factor.context("MLlama Llama3 RoPE needs `factor` parameter.")?;
                let low_freq_factor = low_freq_factor
                    .context("MLlama Llama3 RoPE needs `low_freq_factor` parameter.")?;
                let high_freq_factor = high_freq_factor
                    .context("MLlama Llama3 RoPE needs `high_freq_factor` parameter.")?;

                let low_freq_wavelen = *original_max_position_embeddings as f32 / low_freq_factor;
                let high_freq_wavelen = *original_max_position_embeddings as f32 / high_freq_factor;

                let head_dim = cfg.hidden_size / cfg.num_attention_heads;

                let inv_freq = (0..head_dim)
                    .step_by(2)
                    .map(|i| 1f32 / cfg.rope_theta.powf(i as f32 / head_dim as f32))
                    .map(|freq| {
                        let wavelen = 2. * PI / freq;
                        if wavelen < high_freq_wavelen {
                            freq
                        } else if wavelen > low_freq_wavelen {
                            freq / factor
                        } else {
                            let smooth = (*original_max_position_embeddings as f32 / wavelen
                                - low_freq_factor)
                                / (high_freq_factor - low_freq_factor);
                            (1. - smooth) * freq / factor + smooth * freq
                        }
                    })
                    .collect::<Vec<_>>();
                let inv_freq_len = inv_freq.len();
                let inv_freq = Tensor::from_vec(inv_freq, (1, inv_freq_len), dev)?;

                let t = Tensor::arange(0u32, cfg.max_position_embeddings as u32, dev)?
                    .to_dtype(DType::F32)?
                    .reshape((cfg.max_position_embeddings, 1))?;
                let freqs = t.matmul(&inv_freq)?;
                let sin = freqs.sin()?.to_dtype(dtype)?;
                let cos = freqs.cos()?.to_dtype(dtype)?;
                Ok(Self(RotaryEmbedding {
                    sin,
                    cos,
                    is_gpt_neox,
                }))
            }
            Some(MLlamaRopeScaling {
                rope_type: other, ..
            }) => {
                hanzo_ml::bail!(
                    "MLlama doesn't support any other RoPE type than `llama3`, got {other:?}"
                )
            }
        }
    }

    pub fn forward(
        &self,
        q: &Tensor,
        k: &Tensor,
        seqlen_offsets: &[usize],
    ) -> Result<(Tensor, Tensor)> {
        self.0.forward(q, k, seqlen_offsets)
    }

    pub fn forward_positions(
        &self,
        q: &Tensor,
        k: &Tensor,
        positions: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        self.0.forward_positions(q, k, positions)
    }

    pub fn forward_q_norm(
        &self,
        q: &Tensor,
        q_weight: &Tensor,
        q_eps: f64,
        seqlen_offsets: &[usize],
    ) -> Result<Tensor> {
        self.0.forward_q_norm(q, q_weight, q_eps, seqlen_offsets)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_qk_norm(
        &self,
        q: &Tensor,
        k: &Tensor,
        q_weight: &Tensor,
        k_weight: &Tensor,
        q_eps: f64,
        k_eps: f64,
        seqlen_offsets: &[usize],
    ) -> Result<(Tensor, Tensor)> {
        self.0
            .forward_qk_norm(q, k, q_weight, k_weight, q_eps, k_eps, seqlen_offsets)
    }

    pub fn forward_q_norm_positions(
        &self,
        q: &Tensor,
        q_weight: &Tensor,
        q_eps: f64,
        positions: &Tensor,
    ) -> Result<Tensor> {
        self.0
            .forward_q_norm_positions(q, q_weight, q_eps, positions)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_qk_norm_positions(
        &self,
        q: &Tensor,
        k: &Tensor,
        q_weight: &Tensor,
        k_weight: &Tensor,
        q_eps: f64,
        k_eps: f64,
        positions: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        self.0
            .forward_qk_norm_positions(q, k, q_weight, k_weight, q_eps, k_eps, positions)
    }
}

/// RoPE for SmolLm3
#[derive(Debug, Clone)]
pub struct SmolLm3RotaryEmbedding(RotaryEmbedding);

#[derive(Debug, Clone, Deserialize, Serialize, Default)]
pub enum SmolLm3RopeType {
    #[serde(rename = "llama3")]
    Llama3,
    #[serde(rename = "linear")]
    Linear,
    #[default]
    #[serde(rename = "default")]
    Default,
}

#[derive(Debug, Clone, Deserialize, Serialize, Default)]
pub struct SmolLm3RopeConfig {
    pub factor: f32,
    pub low_freq_factor: Option<f32>,
    pub high_freq_factor: Option<f32>,
    pub original_max_position_embeddings: Option<usize>,
    pub rope_type: SmolLm3RopeType,
}

fn calculate_default_inv_freq_smollm3(cfg: &smollm3::Config) -> Vec<f32> {
    let head_dim = cfg.hidden_size / cfg.num_attention_heads;
    (0..head_dim)
        .step_by(2)
        .map(|i| 1f32 / cfg.rope_theta.powf(i as f32 / head_dim as f32))
        .collect()
}

impl SmolLm3RotaryEmbedding {
    pub fn new_llama3(
        dtype: DType,
        cfg: &smollm3::Config,
        dev: &Device,
        is_gpt_neox: bool,
    ) -> Result<Self> {
        match &cfg.rope_scaling {
            None
            | Some(SmolLm3RopeConfig {
                rope_type: SmolLm3RopeType::Default,
                ..
            }) => Ok(Self(RotaryEmbedding::new(
                cfg.rope_theta,
                cfg.hidden_size / cfg.num_attention_heads,
                cfg.max_position_embeddings,
                dev,
                is_gpt_neox,
                dtype,
            )?)),
            Some(SmolLm3RopeConfig {
                rope_type: SmolLm3RopeType::Llama3,
                factor,
                low_freq_factor,
                high_freq_factor,
                original_max_position_embeddings,
            }) => {
                let low_freq_factor = low_freq_factor.context("low_freq_factor is required")?;
                let high_freq_factor = high_freq_factor.context("high_freq_factor is required")?;
                let original_max_position_embeddings = original_max_position_embeddings
                    .context("original_max_position_embeddings is required")?;

                let low_freq_wavelen = original_max_position_embeddings as f32 / low_freq_factor;
                let high_freq_wavelen = original_max_position_embeddings as f32 / high_freq_factor;

                let inv_freq = calculate_default_inv_freq_smollm3(cfg)
                    .into_iter()
                    .map(|freq| {
                        let wavelen = 2. * PI / freq;
                        if wavelen < high_freq_wavelen {
                            freq
                        } else if wavelen > low_freq_wavelen {
                            freq / *factor
                        } else {
                            let smooth = (original_max_position_embeddings as f32 / wavelen
                                - low_freq_factor)
                                / (high_freq_factor - low_freq_factor);
                            (1. - smooth) * freq / *factor + smooth * freq
                        }
                    })
                    .collect::<Vec<_>>();
                let inv_freq_len = inv_freq.len();
                let inv_freq = Tensor::from_vec(inv_freq, (1, inv_freq_len), dev)?;
                let t = Tensor::arange(0u32, cfg.max_position_embeddings as u32, dev)?
                    .to_dtype(DType::F32)?
                    .reshape((cfg.max_position_embeddings, 1))?;
                let freqs = t.matmul(&inv_freq)?;
                let sin = freqs.sin()?.to_dtype(dtype)?;
                let cos = freqs.cos()?.to_dtype(dtype)?;
                Ok(Self(RotaryEmbedding {
                    sin,
                    cos,
                    is_gpt_neox,
                }))
            }
            Some(SmolLm3RopeConfig {
                rope_type: SmolLm3RopeType::Linear,
                factor,
                ..
            }) => {
                let inv_freq_vec = calculate_default_inv_freq_smollm3(cfg)
                    .into_iter()
                    .map(|freq| freq / *factor)
                    .collect::<Vec<_>>();
                let inv_freq_len = inv_freq_vec.len();
                let inv_freq = Tensor::from_vec(inv_freq_vec, (1, inv_freq_len), dev)?;
                let t = Tensor::arange(0u32, cfg.max_position_embeddings as u32, dev)?
                    .to_dtype(DType::F32)?
                    .reshape((cfg.max_position_embeddings, 1))?;
                let freqs = t.matmul(&inv_freq)?;
                let sin = freqs.sin()?.to_dtype(dtype)?;
                let cos = freqs.cos()?.to_dtype(dtype)?;
                Ok(Self(RotaryEmbedding {
                    sin,
                    cos,
                    is_gpt_neox,
                }))
            }
        }
    }

    pub fn forward(
        &self,
        q: &Tensor,
        k: &Tensor,
        seqlen_offsets: &[usize],
    ) -> Result<(Tensor, Tensor)> {
        self.0.forward(q, k, seqlen_offsets)
    }

    pub fn forward_positions(
        &self,
        q: &Tensor,
        k: &Tensor,
        positions: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        self.0.forward_positions(q, k, positions)
    }

    pub fn forward_q_norm(
        &self,
        q: &Tensor,
        q_weight: &Tensor,
        q_eps: f64,
        seqlen_offsets: &[usize],
    ) -> Result<Tensor> {
        self.0.forward_q_norm(q, q_weight, q_eps, seqlen_offsets)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_qk_norm(
        &self,
        q: &Tensor,
        k: &Tensor,
        q_weight: &Tensor,
        k_weight: &Tensor,
        q_eps: f64,
        k_eps: f64,
        seqlen_offsets: &[usize],
    ) -> Result<(Tensor, Tensor)> {
        self.0
            .forward_qk_norm(q, k, q_weight, k_weight, q_eps, k_eps, seqlen_offsets)
    }

    pub fn forward_q_norm_positions(
        &self,
        q: &Tensor,
        q_weight: &Tensor,
        q_eps: f64,
        positions: &Tensor,
    ) -> Result<Tensor> {
        self.0
            .forward_q_norm_positions(q, q_weight, q_eps, positions)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_qk_norm_positions(
        &self,
        q: &Tensor,
        k: &Tensor,
        q_weight: &Tensor,
        k_weight: &Tensor,
        q_eps: f64,
        k_eps: f64,
        positions: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        self.0
            .forward_qk_norm_positions(q, k, q_weight, k_weight, q_eps, k_eps, positions)
    }
}

// https://github.com/huggingface/transformers/blob/f2c388e3f946862f657acc1e21b272ec946fc66c/src/transformers/models/qwen2_vl/modeling_qwen2_vl.py#L107
#[derive(Debug, Clone)]
pub struct Qwen2VLRotaryEmbedding {
    inv_freq: Tensor,
    mrope_section: Vec<usize>,
}

impl Qwen2VLRotaryEmbedding {
    pub fn new(
        base: f32,
        head_dim: usize,
        device: &Device,
        mrope_section: Vec<usize>,
    ) -> Result<Self> {
        let inv_freq: Vec<_> = (0..head_dim)
            .step_by(2)
            .map(|i| 1f32 / base.powf(i as f32 / head_dim as f32))
            .collect();
        let inv_freq_len = inv_freq.len();
        let inv_freq = Tensor::from_vec(inv_freq, (inv_freq_len,), device)?.to_dtype(DType::F32)?;
        Ok(Self {
            inv_freq,
            mrope_section,
        })
    }

    /// (cos, sin)
    pub fn compute_cos_sin(&self, position_ids: &Tensor, dtype: DType) -> Result<(Tensor, Tensor)> {
        let inv_freq_expanded =
            self.inv_freq
                .reshape((1, 1, (), 1))?
                .repeat((3, position_ids.dim(1)?, 1, 1))?;
        let position_ids_expanded = position_ids.unsqueeze(2)?;
        let freqs = inv_freq_expanded
            .matmul(&position_ids_expanded.to_dtype(inv_freq_expanded.dtype())?)?
            .transpose(2, 3)?
            .contiguous()?;
        let cos = freqs.cos()?;
        let sin = freqs.sin()?;

        let cos = Tensor::cat(
            &cos.split(&self.mrope_section, D::Minus1)?
                .into_iter()
                .enumerate()
                .map(|(i, m)| m.i(i % 3))
                .collect::<Result<Vec<_>>>()?,
            D::Minus1,
        )?
        .squeeze(0)?
        .to_dtype(dtype)?
        .contiguous()?;
        let sin = Tensor::cat(
            &sin.split(&self.mrope_section, D::Minus1)?
                .into_iter()
                .enumerate()
                .map(|(i, m)| m.i(i % 3))
                .collect::<Result<Vec<_>>>()?,
            D::Minus1,
        )?
        .squeeze(0)?
        .to_dtype(dtype)?
        .contiguous()?;

        Ok((cos, sin))
    }

    // https://github.com/huggingface/transformers/blob/f2c388e3f946862f657acc1e21b272ec946fc66c/src/transformers/models/qwen2_vl/modeling_qwen2_vl.py#L203
    pub fn forward(
        &self,
        (cos, sin): &(Tensor, Tensor),
        q: &mut Tensor,
        k: &mut Tensor,
    ) -> Result<()> {
        *q = hanzo_nn::rotary_emb::rope(&q.contiguous()?, cos, sin)?;
        *k = hanzo_nn::rotary_emb::rope(&k.contiguous()?, cos, sin)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_qk_norm(
        &self,
        (cos, sin): &(Tensor, Tensor),
        q: &Tensor,
        k: &Tensor,
        q_weight: &Tensor,
        k_weight: &Tensor,
        q_eps: f64,
        k_eps: f64,
    ) -> Result<(Tensor, Tensor)> {
        qk_rms_norm_mrope(q, k, q_weight, k_weight, q_eps, k_eps, cos, sin, true)
    }
}

/// Qwen3 VL uses **interleaved** MRoPE (not chunked like Qwen2 VL).
/// Frequencies are arranged as THW THW THW... TTTT pattern.
/// See `apply_interleaved_mrope` in modeling_qwen3_vl.py.
#[derive(Debug, Clone)]
pub struct Qwen3VLRotaryEmbedding {
    inv_freq: Tensor,
    /// Which of the three position planes each frequency reads: 0 temporal, 1 H, 2 W.
    /// Built once at init; a per-step Tensor::from_vec would sync the device every decode.
    plane: Tensor,
    /// Multiplies cos and sin: YaRN's attention factor, 1 without it.
    mscale: f64,
}

/// YaRN context extension of a rotary embedding (Peng et al., arXiv:2309.00071), in f32.
///
/// Frequency `i` of a `dim`-wide rotation blends its original value, kept where a rotation turns
/// at least `beta_fast` times over `length` positions, with that value divided by `factor`, used
/// where it turns at most `beta_slow` times, by a linear ramp between; cos and sin are then scaled
/// by `0.1·ln(factor) + 1`, which scales every logit's rotated part by its square.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Yarn {
    /// How many times the trained context the positions reach.
    pub factor: f64,
    /// Positions over which rotations are counted to place the ramp.
    pub length: usize,
    pub beta_fast: f64,
    pub beta_slow: f64,
}

impl Yarn {
    /// YaRN on M-RoPE: positions to `factor` times the `original` context, with rotations counted
    /// over four times `original`, the length the M-RoPE cos/sin table is sized at.
    pub fn mrope(factor: f64, original: usize, beta_fast: f64, beta_slow: f64) -> Result<Self> {
        if factor.is_nan() || factor < 1.0 {
            hanzo_ml::bail!("YaRN factor {factor} shortens the context");
        }
        Ok(Self {
            factor,
            length: 4 * original,
            beta_fast,
            beta_slow,
        })
    }

    /// The positions an [`mrope`](Self::mrope) YaRN reaches: `factor` times the original context.
    pub fn context(&self) -> usize {
        (self.length as f64 / 4.0 * self.factor) as usize
    }

    /// The frequency indices where the ramp starts and ends: index `dim·ln(length / (2π·turns)) /
    /// (2·ln base)` at `beta_fast` turns, floored, and at `beta_slow`, ceiled, clamped to the
    /// `dim / 2` there are.
    pub fn range(&self, base: f64, dim: usize) -> (f64, f64) {
        let at = |turns: f64| {
            dim as f64 * (self.length as f64 / (turns * 2.0 * std::f64::consts::PI)).ln()
                / (2.0 * base.ln())
        };
        (
            at(self.beta_fast).floor().max(0.0),
            at(self.beta_slow).ceil().min(dim as f64 - 1.0),
        )
    }

    /// Frequencies of a `dim`-wide rotation at `base`: `1 / base^(2i/dim)` blended with itself over
    /// `factor` by the linear ramp over [`range`](Self::range).
    pub fn inv_freq(&self, base: f32, dim: usize) -> Vec<f32> {
        let (low, high) = self.range(f64::from(base), dim);
        let (low, mut high) = (low as f32, high as f32);
        if low == high {
            high += 0.001;
        }
        let factor = self.factor as f32;
        (0..dim / 2)
            .map(|i| {
                let pos = base.powf((2 * i) as f32 / dim as f32);
                let ramp = ((i as f32 - low) / (high - low)).clamp(0.0, 1.0);
                let keep = 1.0 - ramp;
                1.0 / (factor * pos) * (1.0 - keep) + 1.0 / pos * keep
            })
            .collect()
    }

    /// The attention factor: `0.1·ln(factor) + 1`, or 1 when `factor` is at most 1.
    pub fn mscale(&self) -> f64 {
        if self.factor <= 1.0 {
            1.0
        } else {
            0.1 * self.factor.ln() + 1.0
        }
    }
}

impl Qwen3VLRotaryEmbedding {
    pub fn new(
        base: f32,
        head_dim: usize,
        device: &Device,
        mrope_section: Vec<usize>,
    ) -> Result<Self> {
        Self::new_yarn(base, head_dim, device, mrope_section, None)
    }

    /// [`new`](Self::new) extended by `yarn` when it is given: its frequencies and its factor on
    /// cos and sin, for every plane alike.
    pub fn new_yarn(
        base: f32,
        head_dim: usize,
        device: &Device,
        mrope_section: Vec<usize>,
        yarn: Option<Yarn>,
    ) -> Result<Self> {
        let inv_freq: Vec<_> = match yarn {
            Some(yarn) => yarn.inv_freq(base, head_dim),
            None => (0..head_dim)
                .step_by(2)
                .map(|i| 1f32 / base.powf(i as f32 / head_dim as f32))
                .collect(),
        };
        let inv_freq_len = inv_freq.len();
        let inv_freq = Tensor::from_vec(inv_freq, (inv_freq_len,), device)?.to_dtype(DType::F32)?;

        // THW THW ... TTTT: H claims 1, 4, 7, ... and W claims 2, 5, 8, ..., each for as many
        // frequencies as its mrope section covers; everything left over stays temporal.
        let half_dim = head_dim / 2;
        let mut plane = vec![0u32; half_dim];
        for (dim_idx, offset) in [(1usize, 1usize), (2usize, 2usize)] {
            for i in (offset..)
                .step_by(3)
                .take(mrope_section[dim_idx])
                .take_while(|&i| i < half_dim)
            {
                plane[i] = dim_idx as u32;
            }
        }
        let plane = Tensor::from_vec(plane, (half_dim,), device)?;

        Ok(Self {
            inv_freq,
            plane,
            mscale: yarn.map_or(1.0, |y| y.mscale()),
        })
    }

    /// Inverse frequencies `[rot_dim / 2]` in F32.
    pub fn inv_freq(&self) -> &Tensor {
        &self.inv_freq
    }

    /// Number of leading rotated dimensions (`2 * inv_freq.len()`).
    pub fn rot_dim(&self) -> usize {
        self.inv_freq.dim(0).unwrap_or(0) * 2
    }

    /// YaRN attention scaling factor (`1.0` when YaRN is inactive).
    pub fn mscale(&self) -> f64 {
        self.mscale
    }

    /// Compute (cos, sin) from 3D position_ids of shape (3, batch, seq_len).
    /// Applies interleaved MRoPE: starts with temporal freqs, then overwrites
    /// H positions (slice 1::3) and W positions (slice 2::3) within their sections.
    pub fn compute_cos_sin(&self, position_ids: &Tensor, dtype: DType) -> Result<(Tensor, Tensor)> {
        // inv_freq: (head_dim/2,) -> (1, 1, head_dim/2, 1) -> expand to (3, batch, head_dim/2, 1)
        let inv_freq_expanded =
            self.inv_freq
                .reshape((1, 1, (), 1))?
                .repeat((3, position_ids.dim(1)?, 1, 1))?;
        // position_ids: (3, batch, seq_len) -> (3, batch, 1, seq_len)
        let position_ids_expanded = position_ids.unsqueeze(2)?;
        // freqs: (3, batch, head_dim/2, 1) @ (3, batch, 1, seq_len) -> (3, batch, head_dim/2, seq_len)
        // -> transpose -> (3, batch, seq_len, head_dim/2)
        let freqs = inv_freq_expanded
            .matmul(&position_ids_expanded.to_dtype(inv_freq_expanded.dtype())?)?
            .transpose(2, 3)?
            .contiguous()?;

        // Interleaved MRoPE: every frequency reads the plane it was assigned, in one gather.
        let (_, batch, seq_len, half_dim) = freqs.dims4()?;
        let plane = self
            .plane
            .reshape((1, 1, 1, half_dim))?
            .broadcast_as((1, batch, seq_len, half_dim))?
            .contiguous()?;
        let freqs_t = freqs.gather(&plane, 0)?.squeeze(0)?;

        // cos/sin from freqs_t -> (batch, seq_len, head_dim/2)
        // hanzo-ml's rope() expects half-dim cos/sin and handles both halves internally. The
        // YaRN factor multiplies them in f32, before the cast.
        let (cos, sin) = if self.mscale == 1.0 {
            (freqs_t.cos()?, freqs_t.sin()?)
        } else {
            (
                (freqs_t.cos()? * self.mscale)?,
                (freqs_t.sin()? * self.mscale)?,
            )
        };
        let cos = cos.to_dtype(dtype)?.contiguous()?;
        let sin = sin.to_dtype(dtype)?.contiguous()?;
        Ok((cos, sin))
    }

    pub fn forward(
        &self,
        (cos, sin): &(Tensor, Tensor),
        q: &mut Tensor,
        k: &mut Tensor,
    ) -> Result<()> {
        *q = hanzo_nn::rotary_emb::rope(&q.contiguous()?, cos, sin)?;
        *k = hanzo_nn::rotary_emb::rope(&k.contiguous()?, cos, sin)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_qk_norm(
        &self,
        (cos, sin): &(Tensor, Tensor),
        q: &Tensor,
        k: &Tensor,
        q_weight: &Tensor,
        k_weight: &Tensor,
        q_eps: f64,
        k_eps: f64,
    ) -> Result<(Tensor, Tensor)> {
        qk_rms_norm_mrope(q, k, q_weight, k_weight, q_eps, k_eps, cos, sin, true)
    }

    /// q/k RMSNorm then NeoX partial RoPE, rounded as the served fused q/k-norm + RoPE kernel
    /// rounds: per head the norm is computed in f32 and rounded to the
    /// activation dtype; RoPE then rotates the first `2·cos.dim(-1)` dims in f32 against the
    /// (activation-dtype) cos/sin table and rounds once; the other dims keep the rounded norm.
    /// `q`, `k`: `[b, heads, s, d]`; weights f32 `[d]` (the Gemma `1 + w`); cos/sin `[b, s, r/2]`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_qk_norm_served(
        &self,
        (cos, sin): &(Tensor, Tensor),
        q: &Tensor,
        k: &Tensor,
        q_weight: &Tensor,
        k_weight: &Tensor,
        eps: f64,
    ) -> Result<(Tensor, Tensor)> {
        if !q.track_op() && !k.track_op() {
            if let (Some(q_out), Some(k_out)) = (
                hanzo_ml::zen6::try_qk_norm_partial_rope(q, q_weight, cos, sin, eps as f32)?,
                hanzo_ml::zen6::try_qk_norm_partial_rope(k, k_weight, cos, sin, eps as f32)?,
            ) {
                return Ok((q_out, k_out));
            }
        }
        let one = |x: &Tensor, w: &Tensor| -> Result<Tensor> {
            let dtype = x.dtype();
            let (_, _, _, d) = x.dims4()?;
            let half = cos.dim(D::Minus1)?;
            let x32 = x.to_dtype(DType::F32)?;
            let inv = ((x32.sqr()?.sum_keepdim(D::Minus1)? / d as f64)? + eps)?
                .sqrt()?
                .recip()?;
            let xn = x32
                .broadcast_mul(&inv)?
                .broadcast_mul(&w.to_dtype(DType::F32)?)?
                .to_dtype(dtype)?
                .to_dtype(DType::F32)?;
            let c = cos.to_dtype(DType::F32)?.unsqueeze(1)?;
            let s = sin.to_dtype(DType::F32)?.unsqueeze(1)?;
            let x1 = xn.narrow(D::Minus1, 0, half)?;
            let x2 = xn.narrow(D::Minus1, half, half)?;
            let o1 = (x1.broadcast_mul(&c)? - x2.broadcast_mul(&s)?)?;
            let o2 = (x2.broadcast_mul(&c)? + x1.broadcast_mul(&s)?)?;
            let pass = xn.narrow(D::Minus1, 2 * half, d - 2 * half)?;
            Tensor::cat(&[o1, o2, pass], D::Minus1)?.to_dtype(dtype)
        };
        Ok((one(q, q_weight)?, one(k, k_weight)?))
    }
}

#[derive(Debug, Clone)]
pub struct Qwen2_5VLRotaryEmbedding {
    inv_freq: Tensor,
    mrope_section: Vec<usize>,
}

impl Qwen2_5VLRotaryEmbedding {
    pub fn new(
        base: f32,
        head_dim: usize,
        device: &Device,
        mrope_section: Vec<usize>,
    ) -> Result<Self> {
        let inv_freq: Vec<_> = (0..head_dim)
            .step_by(2)
            .map(|i| 1f32 / base.powf(i as f32 / head_dim as f32))
            .collect();
        let inv_freq_len = inv_freq.len();
        let inv_freq = Tensor::from_vec(inv_freq, (inv_freq_len,), device)?.to_dtype(DType::F32)?;
        Ok(Self {
            inv_freq,
            mrope_section,
        })
    }

    /// (cos, sin)
    pub fn compute_cos_sin(&self, position_ids: &Tensor, dtype: DType) -> Result<(Tensor, Tensor)> {
        let inv_freq_expanded =
            self.inv_freq
                .reshape((1, 1, (), 1))?
                .repeat((3, position_ids.dim(1)?, 1, 1))?;
        let position_ids_expanded = position_ids.unsqueeze(2)?;
        let freqs = inv_freq_expanded
            .matmul(&position_ids_expanded.to_dtype(inv_freq_expanded.dtype())?)?
            .transpose(2, 3)?
            .contiguous()?;
        let cos = freqs.cos()?;
        let sin = freqs.sin()?;

        let cos = Tensor::cat(
            &cos.split(&self.mrope_section, D::Minus1)?
                .into_iter()
                .enumerate()
                .map(|(i, m)| m.i(i % 3))
                .collect::<Result<Vec<_>>>()?,
            D::Minus1,
        )?
        .squeeze(0)?
        .to_dtype(dtype)?
        .contiguous()?;
        let sin = Tensor::cat(
            &sin.split(&self.mrope_section, D::Minus1)?
                .into_iter()
                .enumerate()
                .map(|(i, m)| m.i(i % 3))
                .collect::<Result<Vec<_>>>()?,
            D::Minus1,
        )?
        .squeeze(0)?
        .to_dtype(dtype)?
        .contiguous()?;

        Ok((cos, sin))
    }

    pub fn forward(
        &self,
        (cos, sin): &(Tensor, Tensor),
        q: &mut Tensor,
        k: &mut Tensor,
    ) -> Result<()> {
        *q = hanzo_nn::rotary_emb::rope(&q.contiguous()?, cos, sin)?;
        *k = hanzo_nn::rotary_emb::rope(&k.contiguous()?, cos, sin)?;
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct DeepSeekV2RotaryEmbedding {
    sin: Tensor,
    cos: Tensor,
    /// `-sin`, precomputed once. The absorbed-output inverse rotation
    /// (`forward_inverse_positions`) rotates by `-θ`; negating the full
    /// [max_pos, dim/2] cache per call (128 MB f32 at 1M ctx) was ~21% of
    /// decode GPU time. It's a derived constant — build it with the cache.
    neg_sin: Tensor,
}

/// Default for YaRN `mscale` / `mscale_all_dim` when a checkpoint omits them
/// (e.g. DeepSeek-V4). `1.0` is the HF default and a magnitude-scale no-op:
/// `yarn_get_mscale(_, 1.0)` collapses to the standard YaRN attention scale.
fn default_yarn_mscale() -> f32 {
    1.0
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(untagged)]
pub enum DeepSeekV2RopeScaling {
    Yarn {
        original_max_position_embeddings: usize,
        beta_fast: f32,
        beta_slow: f32,
        #[serde(default = "default_yarn_mscale")]
        mscale: f32,
        #[serde(default = "default_yarn_mscale")]
        mscale_all_dim: f32,
        factor: f32,
        #[serde(rename = "type")]
        scaling_type: ScaledRopeType,
    },
    LinearOrDynamic {
        #[serde(rename = "type")]
        scaling_type: ScaledRopeType,
        factor: f64,
    },
}

pub struct DeepSeekV2RopeConfig {
    pub rope_scaling: Option<DeepSeekV2RopeScaling>,
    pub max_position_embeddings: usize,
    pub rope_theta: f32,
    pub qk_rope_head_dim: usize,
}

impl DeepSeekV2RotaryEmbedding {
    fn new_unscaled(cfg: &DeepSeekV2RopeConfig, dtype: DType, dev: &Device) -> Result<Self> {
        let max_seq_len = cfg.max_position_embeddings;
        let dim = cfg.qk_rope_head_dim;

        let inv_freq: Vec<_> = (0..dim)
            .step_by(2)
            .map(|i| 1f32 / cfg.rope_theta.powf(i as f32 / dim as f32))
            .collect();
        let inv_freq_len = inv_freq.len();
        let inv_freq = Tensor::from_vec(inv_freq, (1, inv_freq_len), dev)?;
        let t = Tensor::arange(0u32, max_seq_len as u32, dev)?
            .to_dtype(DType::F32)?
            .reshape((max_seq_len, 1))?;
        let freqs = t.matmul(&inv_freq)?;

        let sin = freqs.sin()?.to_dtype(dtype)?;
        let cos = freqs.cos()?.to_dtype(dtype)?;
        let neg_sin = sin.neg()?;

        Ok(Self { sin, cos, neg_sin })
    }

    fn yarn_find_correction_dim(
        num_rot: f32,
        dim: usize,
        base: f32,
        max_position_embeddings: usize,
    ) -> f32 {
        (dim as f32 * (max_position_embeddings as f32 / (num_rot * 2. * PI)).ln())
            / (2. * base.ln())
    }

    fn yarn_find_correction_range(
        low_rot: f32,
        high_rot: f32,
        dim: usize,
        base: f32,
        max_position_embeddings: usize,
    ) -> (f32, f32) {
        let low =
            Self::yarn_find_correction_dim(low_rot, dim, base, max_position_embeddings).floor();
        let high =
            Self::yarn_find_correction_dim(high_rot, dim, base, max_position_embeddings).ceil();
        (low.max(0.), high.min(dim as f32 - 1.))
    }

    fn yarn_linear_ramp_mask(min: f32, mut max: f32, dim: usize, dev: &Device) -> Result<Tensor> {
        if min == max {
            // https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite/blob/604d5664dddd88a0433dbae533b7fe9472482de0/modeling_deepseek.py#L255
            max += 0.001;
        }
        let linear_func =
            ((Tensor::arange(0f32, dim as f32, dev)? - min as f64)? / (max as f64 - min as f64))?;
        linear_func.clamp(0., 1)
    }

    pub(crate) fn yarn_get_mscale(scale: f32, mscale: f32) -> f32 {
        if scale <= 1. {
            return 1.;
        }
        0.1 * mscale * scale.ln() + 1.
    }

    #[allow(clippy::too_many_arguments)]
    fn new_yarn(
        cfg: &DeepSeekV2RopeConfig,
        dtype: DType,
        dev: &Device,
        original_max_position_embeddings: usize,
        beta_fast: f32,
        beta_slow: f32,
        factor: f32,
        mscale: f32,
        mscale_all_dim: f32,
    ) -> Result<Self> {
        let freq_extra: Vec<_> = (0..cfg.qk_rope_head_dim)
            .step_by(2)
            .map(|i| 1f32 / cfg.rope_theta.powf(i as f32 / cfg.qk_rope_head_dim as f32))
            .collect();
        let freq_extra_len = freq_extra.len();
        let freq_extra = Tensor::from_vec(freq_extra, freq_extra_len, dev)?;
        let freq_inter: Vec<_> = (0..cfg.qk_rope_head_dim)
            .step_by(2)
            .map(|i| 1f32 / (factor * cfg.rope_theta.powf(i as f32 / cfg.qk_rope_head_dim as f32)))
            .collect();
        let freq_inter_len = freq_inter.len();
        let freq_inter = Tensor::from_vec(freq_inter, (1, freq_inter_len), dev)?;

        let (low, high) = Self::yarn_find_correction_range(
            beta_fast,
            beta_slow,
            cfg.qk_rope_head_dim,
            cfg.rope_theta,
            original_max_position_embeddings,
        );
        let inv_freq_mask =
            (1. - Self::yarn_linear_ramp_mask(low, high, cfg.qk_rope_head_dim / 2, dev)?)?;
        let inv_freq = freq_inter
            .broadcast_mul(&(1. - &inv_freq_mask)?)?
            .broadcast_add(&freq_extra.broadcast_mul(&inv_freq_mask)?)?;

        let t = Tensor::arange(0u32, cfg.max_position_embeddings as u32, dev)?
            .to_dtype(DType::F32)?
            .reshape((cfg.max_position_embeddings, 1))?;
        let freqs = t.matmul(&inv_freq)?;

        let mscale =
            Self::yarn_get_mscale(factor, mscale) / Self::yarn_get_mscale(factor, mscale_all_dim);
        let sin = (freqs.sin()? * mscale as f64)?.to_dtype(dtype)?;
        let cos = (freqs.cos()? * mscale as f64)?.to_dtype(dtype)?;
        let neg_sin = sin.neg()?;

        Ok(Self { sin, cos, neg_sin })
    }

    pub fn new(cfg: &DeepSeekV2RopeConfig, dtype: DType, dev: &Device) -> Result<Self> {
        match &cfg.rope_scaling {
            Some(DeepSeekV2RopeScaling::LinearOrDynamic {
                scaling_type: _,
                factor: _,
            }) => hanzo_ml::bail!("linear and dynamic rope are not implemented yet!"),
            Some(DeepSeekV2RopeScaling::Yarn {
                original_max_position_embeddings,
                beta_fast,
                beta_slow,
                factor,
                mscale,
                mscale_all_dim,
                scaling_type: _,
            }) => Self::new_yarn(
                cfg,
                dtype,
                dev,
                *original_max_position_embeddings,
                *beta_fast,
                *beta_slow,
                *factor,
                *mscale,
                *mscale_all_dim,
            ),
            None => Self::new_unscaled(cfg, dtype, dev),
        }
    }

    pub fn forward(
        &self,
        q: &Tensor,
        k: &Tensor,
        seqlen_offsets: &[usize],
    ) -> Result<(Tensor, Tensor)> {
        let (batch, _, seq_len, _) = q.dims4()?;
        let (cos, sin) = selected_rope_cache(&self.cos, &self.sin, batch, seq_len, seqlen_offsets)?;
        // Match the f32 rope cache to a single-dtype bf16/f16 query (no-op when q is F32).
        let (cos, sin) = match_rope_dtype(cos, sin, q)?;
        apply_rotary_selected_qk(q, k, &cos, &sin, false)
    }

    pub fn forward_positions(
        &self,
        q: &Tensor,
        k: &Tensor,
        positions: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        apply_rotary_positions_qk(q, k, &self.cos, &self.sin, positions, false)
    }

    /// Inverse rotation (un-rotate): rotate by `-θ`, i.e. negate `sin` while
    /// keeping `cos`. Used by DeepSeek-V4's absorbed MLA to remove the positional
    /// component the latent K==V carried, from the attention output before the
    /// grouped o-projection (`apply_rotary_emb(o, …, inverse=True)`).
    pub fn forward_inverse_positions(&self, x: &Tensor, positions: &Tensor) -> Result<Tensor> {
        // `neg_sin` is precomputed (see struct) — the per-position gather picks the
        // one row it needs; negating the whole cache here was ~21% of decode time.
        let (x, _) = apply_rotary_positions_qk(x, x, &self.cos, &self.neg_sin, positions, false)?;
        Ok(x)
    }
}

#[derive(Debug, Clone)]
pub struct Phi4MMRotaryEmbedding {
    short_sin: Tensor,
    short_cos: Tensor,
    long_cos: Option<Tensor>,
    long_sin: Option<Tensor>,
    original_max_position_embeddings: usize,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Phi4MMScaledRopeType {
    #[serde(alias = "longrope")]
    LongRope,
    #[default]
    Default,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Phi4MMRopeScalingConfig {
    short_factor: Option<Vec<f64>>,
    long_factor: Option<Vec<f64>>,
    #[serde(rename = "type")]
    scaling_type: Phi4MMScaledRopeType,
}

impl Phi4MMRotaryEmbedding {
    fn new_unscaled(cfg: &Phi4MMConfig, dtype: DType, dev: &Device) -> Result<Self> {
        let max_seq_len = cfg.max_position_embeddings;
        let dim = (cfg.head_dim() as f64 * cfg.partial_rotary_factor) as usize;

        let inv_freq: Vec<_> = (0..dim)
            .step_by(2)
            .map(|i| 1f32 / cfg.rope_theta.powf(i as f64 / dim as f64) as f32)
            .collect();
        let inv_freq_len = inv_freq.len();
        let inv_freq = Tensor::from_vec(inv_freq, (1, inv_freq_len), dev)?;
        let t = Tensor::arange(0u32, max_seq_len as u32, dev)?
            .to_dtype(DType::F32)?
            .reshape((max_seq_len, 1))?;
        let freqs = t.matmul(&inv_freq)?;
        let sin = freqs.sin()?.to_dtype(dtype)?;
        let cos = freqs.cos()?.to_dtype(dtype)?;
        Ok(Self {
            short_cos: cos,
            short_sin: sin,
            long_cos: None,
            long_sin: None,
            original_max_position_embeddings: cfg.original_max_position_embeddings,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn new_longrope(
        short_factor: &[f64],
        long_factor: &[f64],
        cfg: &Phi4MMConfig,
        dtype: DType,
        dev: &Device,
    ) -> Result<Self> {
        let max_seq_len = cfg.max_position_embeddings;
        let dim = (cfg.head_dim() as f64 * cfg.partial_rotary_factor) as usize;

        // Calculate scale
        let scale =
            cfg.max_position_embeddings as f64 / cfg.original_max_position_embeddings as f64;
        let scaling_factor = if scale <= 1.0 {
            1.0
        } else {
            (1.0 + scale.ln() / (cfg.original_max_position_embeddings as f64).ln()).sqrt()
        };

        // Short cos/sin
        let inv_freq_short: Vec<_> = (0..dim)
            .step_by(2)
            .enumerate()
            .map(|(k, i)| {
                1f32 / (short_factor[k] * cfg.rope_theta.powf(i as f64 / dim as f64)) as f32
            })
            .collect();
        let inv_freq_len_short = inv_freq_short.len();
        let inv_freq_short = Tensor::from_vec(inv_freq_short, (1, inv_freq_len_short), dev)?;
        let t_short = Tensor::arange(0u32, max_seq_len as u32, dev)?
            .to_dtype(DType::F32)?
            .reshape((max_seq_len, 1))?;
        let freqs_short = t_short.matmul(&inv_freq_short)?;
        let sin_short = (freqs_short.sin()?.to_dtype(dtype)? * scaling_factor)?;
        let cos_short = (freqs_short.cos()?.to_dtype(dtype)? * scaling_factor)?;

        // Long cos/sin
        let inv_freq_long: Vec<_> = (0..dim)
            .step_by(2)
            .enumerate()
            .map(|(k, i)| {
                1f32 / (long_factor[k] * cfg.rope_theta.powf(i as f64 / dim as f64)) as f32
            })
            .collect();
        let inv_freq_len_long = inv_freq_long.len();
        let inv_freq_long = Tensor::from_vec(inv_freq_long, (1, inv_freq_len_long), dev)?;
        let t_long = Tensor::arange(0u32, max_seq_len as u32, dev)?
            .to_dtype(DType::F32)?
            .reshape((max_seq_len, 1))?;
        let freqs_long = t_long.matmul(&inv_freq_long)?;
        let sin_long = (freqs_long.sin()?.to_dtype(dtype)? * scaling_factor)?;
        let cos_long = (freqs_long.cos()?.to_dtype(dtype)? * scaling_factor)?;

        Ok(Self {
            short_cos: cos_short,
            short_sin: sin_short,
            long_cos: Some(cos_long),
            long_sin: Some(sin_long),
            original_max_position_embeddings: cfg.original_max_position_embeddings,
        })
    }

    pub fn new(dtype: DType, cfg: &Phi4MMConfig, dev: &Device) -> Result<Self> {
        match &cfg.rope_scaling {
            Some(Phi4MMRopeScalingConfig {
                scaling_type: Phi4MMScaledRopeType::LongRope,
                short_factor: Some(short_factor),
                long_factor: Some(long_factor),
            }) => Self::new_longrope(short_factor, long_factor, cfg, dtype, dev),

            _ => Self::new_unscaled(cfg, dtype, dev),
        }
    }

    /// Returns (sin, cos) taking into account LongRope
    fn get_long_or_short_sin_cos(&self, position_ids: &[usize]) -> (&Tensor, &Tensor) {
        if self.long_cos.is_none() {
            return (&self.short_sin, &self.short_cos);
        }
        let seq_len = position_ids.iter().max().unwrap() + 1;
        if seq_len > self.original_max_position_embeddings {
            (
                self.long_sin.as_ref().unwrap(),
                self.long_cos.as_ref().unwrap(),
            )
        } else {
            (&self.short_sin, &self.short_cos)
        }
    }

    pub fn forward(
        &self,
        q: &Tensor,
        k: &Tensor,
        seqlen_offsets: &[usize],
        position_ids: &[usize],
    ) -> Result<(Tensor, Tensor)> {
        let (sin, cos) = self.get_long_or_short_sin_cos(position_ids);
        let (batch, _, seq_len, _) = q.dims4()?;
        let (cos, sin) = selected_rope_cache(cos, sin, batch, seq_len, seqlen_offsets)?;
        apply_rotary_selected_qk(q, k, &cos, &sin, true)
    }

    pub fn forward_positions(
        &self,
        q: &Tensor,
        k: &Tensor,
        positions: &Tensor,
        position_ids: &[usize],
    ) -> Result<(Tensor, Tensor)> {
        let (sin, cos) = self.get_long_or_short_sin_cos(position_ids);
        apply_rotary_positions_qk(q, k, cos, sin, positions, true)
    }
}

#[derive(Debug, Clone)]
pub struct Gemma3nRotaryEmbedding(RotaryEmbedding);

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Gemma3nScaledRopeType {
    #[serde(alias = "linear")]
    Linear,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Gemma3nRopeScalingConfig {
    factor: f64,
    rope_type: Gemma3nScaledRopeType,
}

impl Gemma3nRotaryEmbedding {
    fn new_linear(
        cfg: &Gemma3nTextConfig,
        factor: f64,
        is_gpt_neox: bool,
        dtype: DType,
        dev: &Device,
    ) -> Result<Self> {
        let max_seq_len = cfg.max_position_embeddings;
        let dim = cfg.head_dim;

        let inv_freq: Vec<_> = (0..dim)
            .step_by(2)
            .map(|i| 1f32 / cfg.rope_theta.powf(i as f64 / dim as f64) as f32)
            .collect();
        let inv_freq_len = inv_freq.len();
        let inv_freq = Tensor::from_vec(inv_freq, (1, inv_freq_len), dev)?;
        let inv_freq = (inv_freq / factor)?;

        let t = Tensor::arange(0u32, max_seq_len as u32, dev)?
            .to_dtype(DType::F32)?
            .reshape((max_seq_len, 1))?;
        let freqs = t.matmul(&inv_freq)?;
        let sin = freqs.sin()?.to_dtype(dtype)?;
        let cos = freqs.cos()?.to_dtype(dtype)?;
        Ok(Self(RotaryEmbedding {
            cos,
            sin,
            is_gpt_neox,
        }))
    }

    pub fn new(
        is_gpt_neox: bool,
        dtype: DType,
        cfg: &Gemma3nTextConfig,
        dev: &Device,
    ) -> Result<Self> {
        match &cfg.rope_scaling {
            Some(Gemma3RopeScalingConfig {
                rope_type: Gemma3ScaledRopeType::Linear,
                factor,
            }) => Self::new_linear(cfg, *factor, is_gpt_neox, dtype, dev),

            _ => Self::new_linear(cfg, 1.0, is_gpt_neox, dtype, dev),
        }
    }

    pub fn get_cos_sin(&self) -> Result<(Tensor, Tensor)> {
        self.0.get_cos_sin()
    }

    pub fn forward(
        &self,
        q: &Tensor,
        k: &Tensor,
        seqlen_offsets: &[usize],
    ) -> Result<(Tensor, Tensor)> {
        self.0.forward(q, k, seqlen_offsets)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_qk_norm(
        &self,
        q: &Tensor,
        k: &Tensor,
        q_weight: &Tensor,
        k_weight: &Tensor,
        q_eps: f64,
        k_eps: f64,
        seqlen_offsets: &[usize],
    ) -> Result<(Tensor, Tensor)> {
        self.0
            .forward_qk_norm(q, k, q_weight, k_weight, q_eps, k_eps, seqlen_offsets)
    }

    pub fn forward_positions(
        &self,
        q: &Tensor,
        k: &Tensor,
        positions: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        self.0.forward_positions(q, k, positions)
    }

    pub fn forward_q_norm_positions(
        &self,
        q: &Tensor,
        q_weight: &Tensor,
        q_eps: f64,
        positions: &Tensor,
    ) -> Result<Tensor> {
        self.0
            .forward_q_norm_positions(q, q_weight, q_eps, positions)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_qk_norm_positions(
        &self,
        q: &Tensor,
        k: &Tensor,
        q_weight: &Tensor,
        k_weight: &Tensor,
        q_eps: f64,
        k_eps: f64,
        positions: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        self.0
            .forward_qk_norm_positions(q, k, q_weight, k_weight, q_eps, k_eps, positions)
    }
}

#[derive(Debug, Clone)]
pub struct Gemma3RotaryEmbedding(RotaryEmbedding);

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Gemma3ScaledRopeType {
    #[serde(alias = "linear")]
    Linear,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Gemma3RopeScalingConfig {
    factor: f64,
    rope_type: Gemma3ScaledRopeType,
}

impl Gemma3RotaryEmbedding {
    fn new_linear(
        cfg: &Gemma3TextConfig,
        factor: f64,
        is_gpt_neox: bool,
        dtype: DType,
        dev: &Device,
    ) -> Result<Self> {
        let max_seq_len = cfg.max_position_embeddings;
        let dim = cfg.head_dim;

        let inv_freq: Vec<_> = (0..dim)
            .step_by(2)
            .map(|i| 1f32 / cfg.rope_theta.powf(i as f64 / dim as f64) as f32)
            .collect();
        let inv_freq_len = inv_freq.len();
        let inv_freq = Tensor::from_vec(inv_freq, (1, inv_freq_len), dev)?;
        let inv_freq = (inv_freq / factor)?;

        let t = Tensor::arange(0u32, max_seq_len as u32, dev)?
            .to_dtype(DType::F32)?
            .reshape((max_seq_len, 1))?;
        let freqs = t.matmul(&inv_freq)?;
        let sin = freqs.sin()?.to_dtype(dtype)?;
        let cos = freqs.cos()?.to_dtype(dtype)?;
        Ok(Self(RotaryEmbedding {
            cos,
            sin,
            is_gpt_neox,
        }))
    }

    pub fn new(
        is_gpt_neox: bool,
        dtype: DType,
        cfg: &Gemma3TextConfig,
        dev: &Device,
    ) -> Result<Self> {
        match &cfg.rope_scaling {
            Some(Gemma3RopeScalingConfig {
                rope_type: Gemma3ScaledRopeType::Linear,
                factor,
            }) => Self::new_linear(cfg, *factor, is_gpt_neox, dtype, dev),

            _ => Self::new_linear(cfg, 1.0, is_gpt_neox, dtype, dev),
        }
    }

    fn new_linear_embedding_gemma(
        cfg: &EmbeddingGemmaConfig,
        factor: f64,
        is_gpt_neox: bool,
        dtype: DType,
        dev: &Device,
    ) -> Result<Self> {
        let max_seq_len = cfg.max_position_embeddings;
        let dim = cfg.head_dim;

        let inv_freq: Vec<_> = (0..dim)
            .step_by(2)
            .map(|i| 1f32 / cfg.rope_theta.powf(i as f64 / dim as f64) as f32)
            .collect();
        let inv_freq_len = inv_freq.len();
        let inv_freq = Tensor::from_vec(inv_freq, (1, inv_freq_len), dev)?;
        let inv_freq = (inv_freq / factor)?;

        let t = Tensor::arange(0u32, max_seq_len as u32, dev)?
            .to_dtype(DType::F32)?
            .reshape((max_seq_len, 1))?;
        let freqs = t.matmul(&inv_freq)?;
        let sin = freqs.sin()?.to_dtype(dtype)?;
        let cos = freqs.cos()?.to_dtype(dtype)?;
        Ok(Self(RotaryEmbedding {
            cos,
            sin,
            is_gpt_neox,
        }))
    }

    pub fn new_embedding_gemma(
        is_gpt_neox: bool,
        dtype: DType,
        cfg: &EmbeddingGemmaConfig,
        dev: &Device,
    ) -> Result<Self> {
        match &cfg.rope_scaling {
            Some(Gemma3RopeScalingConfig {
                rope_type: Gemma3ScaledRopeType::Linear,
                factor,
            }) => Self::new_linear_embedding_gemma(cfg, *factor, is_gpt_neox, dtype, dev),

            _ => Self::new_linear_embedding_gemma(cfg, 1.0, is_gpt_neox, dtype, dev),
        }
    }

    pub fn forward(
        &self,
        q: &Tensor,
        k: &Tensor,
        seqlen_offsets: &[usize],
    ) -> Result<(Tensor, Tensor)> {
        self.0.forward(q, k, seqlen_offsets)
    }

    pub fn forward_q_norm(
        &self,
        q: &Tensor,
        q_weight: &Tensor,
        q_eps: f64,
        seqlen_offsets: &[usize],
    ) -> Result<Tensor> {
        self.0.forward_q_norm(q, q_weight, q_eps, seqlen_offsets)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_qk_norm(
        &self,
        q: &Tensor,
        k: &Tensor,
        q_weight: &Tensor,
        k_weight: &Tensor,
        q_eps: f64,
        k_eps: f64,
        seqlen_offsets: &[usize],
    ) -> Result<(Tensor, Tensor)> {
        self.0
            .forward_qk_norm(q, k, q_weight, k_weight, q_eps, k_eps, seqlen_offsets)
    }

    pub fn forward_positions(
        &self,
        q: &Tensor,
        k: &Tensor,
        positions: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        self.0.forward_positions(q, k, positions)
    }

    pub fn forward_q_norm_positions(
        &self,
        q: &Tensor,
        q_weight: &Tensor,
        q_eps: f64,
        positions: &Tensor,
    ) -> Result<Tensor> {
        self.0
            .forward_q_norm_positions(q, q_weight, q_eps, positions)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_qk_norm_positions(
        &self,
        q: &Tensor,
        k: &Tensor,
        q_weight: &Tensor,
        k_weight: &Tensor,
        q_eps: f64,
        k_eps: f64,
        positions: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        self.0
            .forward_qk_norm_positions(q, k, q_weight, k_weight, q_eps, k_eps, positions)
    }
}

pub struct DiaRotaryEmbedding {
    timescale: Tensor,
    dtype: DType,
}

impl DiaRotaryEmbedding {
    pub fn new(
        min_timescale: f32,
        max_timescale: f32,
        head_dim: usize,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        assert_eq!(head_dim % 2, 0);
        let half_embedding_dim = head_dim / 2;

        let fraction = (0..half_embedding_dim).map(|i| 2f32 * i as f32 / head_dim as f32);
        let timescale = fraction
            .into_iter()
            .map(|x| min_timescale * (max_timescale / min_timescale).powf(x))
            .collect::<Vec<_>>();

        let timescale_len = timescale.len();
        let timescale = Tensor::from_vec(timescale, timescale_len, device)?;

        Ok(Self { timescale, dtype })
    }

    pub fn forward(&self, xs: &Tensor, positions: &Tensor) -> Result<Tensor> {
        let freqs = positions
            .unsqueeze(D::Minus1)?
            .unsqueeze(D::Minus1)?
            .broadcast_div(&self.timescale)?;

        let sin = freqs.sin()?.to_dtype(self.dtype)?;
        let cos = freqs.cos()?.to_dtype(self.dtype)?;

        let split = xs.chunk(2, D::Minus1)?;
        let first_half = &split[0];
        let second_half = &split[1];

        let first_part = (first_half.broadcast_mul(&cos)? - second_half.broadcast_mul(&sin)?)?;
        let second_part = (second_half.broadcast_mul(&cos)? + first_half.broadcast_mul(&sin)?)?;

        Tensor::cat(&[first_part, second_part], D::Minus1)
    }
}
#[derive(Debug, Clone)]
pub struct QLinear {
    inner: QMatMul,
    bias: Option<Tensor>,
    dtype: DType,
}

impl QLinear {
    pub fn new<R: std::io::Read + std::io::Seek>(
        ct: &mut Content<'_, R>,
        name: &str,
        device: &Device,
    ) -> Result<Self> {
        let w = ct.tensor(&format!("{name}.weight"), device)?;
        let b = ct.tensor(&format!("{name}.bias"), device)?;
        let inner = QMatMul::from_qtensor(w)?;
        let bias = b.dequantize(device)?;
        Ok(Self {
            inner,
            bias: Some(bias),
            dtype: DType::F32,
        })
    }

    pub fn from_linear(linear: Linear) -> Self {
        Self {
            inner: QMatMul::Tensor(linear.weight().clone()),
            bias: linear.bias().cloned(),
            dtype: linear.weight().dtype(),
        }
    }

    pub fn from_parts(w: Tensor, b: Option<Tensor>) -> Self {
        let dtype = w.dtype();
        Self {
            inner: QMatMul::Tensor(w),
            bias: b,
            dtype,
        }
    }

    pub fn from_qparts(w: QTensor, b: Option<Tensor>) -> Self {
        if let Some(ref b) = b {
            assert_eq!(b.dtype(), DType::F32);
        }
        Self {
            inner: QMatMul::QTensor(Arc::new(w)),
            bias: b,
            dtype: DType::F32,
        }
    }

    pub fn from_old_and_qmatmul(inner: QMatMul, old: &Self) -> Self {
        Self {
            inner,
            bias: old.bias.clone(),
            dtype: old.dtype,
        }
    }

    pub fn inner(&mut self) -> &mut QMatMul {
        &mut self.inner
    }

    pub fn inner_ref(&self) -> &QMatMul {
        &self.inner
    }

    pub fn is_quant(&self) -> bool {
        matches!(self.inner, QMatMul::QTensor(_))
    }

    pub fn bias(&self) -> Option<&Tensor> {
        self.bias.as_ref()
    }

    pub fn bias_mut(&mut self) -> Option<&mut Tensor> {
        self.bias.as_mut()
    }
}

impl Module for QLinear {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let xs = if self.is_quant() {
            xs.to_dtype(DType::F32)?
        } else {
            xs.clone()
        };
        if let Some(bias) = &self.bias {
            self.inner
                .forward(&xs)?
                .broadcast_add(bias)?
                .to_dtype(self.dtype)
        } else {
            self.inner.forward(&xs)?.to_dtype(self.dtype)
        }
    }
}

#[derive(Debug, Clone)]
pub struct RotaryEmbedding {
    cos: Tensor,
    sin: Tensor,
    is_gpt_neox: bool,
}

fn selected_rope_cache(
    cos: &Tensor,
    sin: &Tensor,
    batch: usize,
    seq_len: usize,
    seqlen_offsets: &[usize],
) -> Result<(Tensor, Tensor)> {
    if seqlen_offsets.len() == 1 {
        Ok((
            cos.narrow(0, seqlen_offsets[0], seq_len)?,
            sin.narrow(0, seqlen_offsets[0], seq_len)?,
        ))
    } else {
        if seqlen_offsets.len() != batch {
            hanzo_ml::bail!(
                "RoPE offset count {} does not match batch size {batch}",
                seqlen_offsets.len()
            );
        }
        let mut cos_s = Vec::with_capacity(batch);
        let mut sin_s = Vec::with_capacity(batch);
        for offset in seqlen_offsets {
            cos_s.push(cos.narrow(0, *offset, seq_len)?);
            sin_s.push(sin.narrow(0, *offset, seq_len)?);
        }
        Ok((Tensor::cat(&cos_s, 0)?, Tensor::cat(&sin_s, 0)?))
    }
}

fn post_rope_output(mut x: Tensor) -> Result<Tensor> {
    if !crate::using_flash_attn() {
        x = x.contiguous()?;
    }
    Ok(x)
}

pub(crate) fn apply_rotary_selected_qk(
    q: &Tensor,
    k: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    is_gpt_neox: bool,
) -> Result<(Tensor, Tensor)> {
    let (q, k) = hanzo_quant::rotary::apply_rotary_qk(q, k, cos, sin, is_gpt_neox)?;
    Ok((post_rope_output(q)?, post_rope_output(k)?))
}

#[allow(dead_code)]
pub(crate) fn apply_rotary_selected_q(
    q: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    is_gpt_neox: bool,
) -> Result<Tensor> {
    post_rope_output(hanzo_quant::rotary::apply_rotary_q(
        q,
        cos,
        sin,
        is_gpt_neox,
    )?)
}

/// Positions-aware RoPE has a custom-op forward only for CPU and Metal
/// (`hanzo_quant::rotary`). Every other device — CUDA fallback, ROCm without its
/// native fused kernel, Vulkan, and any future backend — runs the portable
/// on-device gather path: `index_select` the live cos/sin rows from the DEVICE
/// `positions` tensor and dispatch the standard `rope` op. Numerically identical,
/// no host round-trip. This is the single place that decides "gather vs custom op".
#[inline]
fn rope_needs_gather(device: &Device) -> bool {
    !device.is_cpu() && !device.is_metal()
}

pub(crate) fn apply_rotary_positions_qk(
    q: &Tensor,
    k: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    positions: &Tensor,
    is_gpt_neox: bool,
) -> Result<(Tensor, Tensor)> {
    // ROCm has a native positions-aware fused kernel; prefer it.
    #[cfg(feature = "rocm")]
    if q.device().is_rocm() {
        return rocm_rope_positions_qk(q, k, cos, sin, positions, is_gpt_neox);
    }
    if rope_needs_gather(q.device()) {
        return rope_positions_via_gather(q, k, cos, sin, positions, is_gpt_neox);
    }
    let (q, k) =
        hanzo_quant::rotary::apply_rotary_qk_positions(q, k, cos, sin, positions, is_gpt_neox)?;
    Ok((post_rope_output(q)?, post_rope_output(k)?))
}

pub(crate) fn apply_rotary_positions_q(
    q: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    positions: &Tensor,
    is_gpt_neox: bool,
) -> Result<Tensor> {
    if rope_needs_gather(q.device()) {
        return rope_positions_via_gather_q(q, cos, sin, positions, is_gpt_neox);
    }
    post_rope_output(hanzo_quant::rotary::apply_rotary_q_positions(
        q,
        cos,
        sin,
        positions,
        is_gpt_neox,
    )?)
}

#[allow(clippy::too_many_arguments)]
#[cfg(feature = "vulkan")]
fn vulkan_qk_rms_norm_rope(
    q: &Tensor,
    k: &Tensor,
    q_weight: &Tensor,
    k_weight: &Tensor,
    q_eps: f64,
    k_eps: f64,
    cos: &Tensor,
    sin: &Tensor,
) -> Result<Option<(Tensor, Tensor)>> {
    use hanzo_ml::{Device, Storage};
    let (b, h, s, d) = q.dims4()?;
    let hkv = k.dim(1)?;
    if cos.dim(cos.rank() - 1)? != d / 2 {
        return Ok(None); // only the standard [s, d/2] half-rotary cache
    }
    let dev = match q.device() {
        Device::Vulkan(dv) => dv.clone(),
        _ => return Ok(None),
    };
    let q = q.contiguous()?;
    let k = k.contiguous()?;
    let qw = q_weight.contiguous()?;
    let kw = k_weight.contiguous()?;
    let cos = cos.contiguous()?;
    let sin = sin.contiguous()?;
    let (qs, _) = q.storage_and_layout();
    let (ks, _) = k.storage_and_layout();
    let (qws, _) = qw.storage_and_layout();
    let (kws, _) = kw.storage_and_layout();
    let (cs, _) = cos.storage_and_layout();
    let (sis, _) = sin.storage_and_layout();
    let (
        Storage::Vulkan(_qv),
        Storage::Vulkan(_kv),
        Storage::Vulkan(_qwv),
        Storage::Vulkan(_kwv),
        Storage::Vulkan(_cv),
        Storage::Vulkan(_siv),
    ) = (&*qs, &*ks, &*qws, &*kws, &*cs, &*sis)
    else {
        return Ok(None);
    };
    // Fused per-head RMSNorm+RoPE (`qk_norm_rope_gpu`) is not yet wired in hanzo-ml; returning None
    // routes this through the standard (unfused) norm+rope path. Perf follow-up, not correctness.
    let _ = (dev, b, h, hkv, s, d, q_eps, k_eps);
    Ok(None)
}

#[allow(clippy::too_many_arguments)]
pub fn qk_rms_norm_rope(
    q: &Tensor,
    k: &Tensor,
    q_weight: &Tensor,
    k_weight: &Tensor,
    q_eps: f64,
    k_eps: f64,
    cos_cache: &Tensor,
    sin_cache: &Tensor,
    is_gpt_neox: bool,
    seqlen_offsets: &[usize],
) -> Result<(Tensor, Tensor)> {
    let (batch, _, seq_len, _) = q.dims4()?;
    let (cos, sin) = selected_rope_cache(cos_cache, sin_cache, batch, seq_len, seqlen_offsets)?;
    // CUDA rope kernels are dtype-strict; match the f32 cache to a native bf16/f16 query so the
    // fused path and the plain rope both accept it. ROCm (no cuda feature) keeps the f32 cache.
    #[cfg(feature = "cuda")]
    let (cos, sin) = match_rope_dtype(cos, sin, q)?;

    #[cfg(feature = "cuda")]
    if let Some((q, Some(k))) = crate::ops::try_cuda_qk_rms_norm_rope(
        q,
        Some(k),
        q_weight,
        Some(k_weight),
        q_eps as f32,
        k_eps as f32,
        &cos,
        &sin,
        is_gpt_neox,
    )? {
        return Ok((q, k));
    }

    #[cfg(feature = "vulkan")]
    if is_gpt_neox
        && q.device().is_vulkan()
        && std::env::var("VK_FUSED_QKNORM")
            .map(|v| v != "0")
            .unwrap_or(true)
    {
        if let Some(res) =
            vulkan_qk_rms_norm_rope(q, k, q_weight, k_weight, q_eps, k_eps, &cos, &sin)?
        {
            return Ok(res);
        }
    }

    let rope = if is_gpt_neox {
        hanzo_nn::rotary_emb::rope
    } else {
        hanzo_nn::rotary_emb::rope_i
    };
    let q = hanzo_nn::ops::rms_norm(&q.contiguous()?, q_weight, q_eps as f32)?;
    let k = hanzo_nn::ops::rms_norm(&k.contiguous()?, k_weight, k_eps as f32)?;

    #[cfg(feature = "cuda")]
    if q.device().is_cuda() && q.dim(1)? == k.dim(1)? && cos.dim(0)? == batch * seq_len {
        let qh = q.dim(1)?;
        let n_embd = q.dim(D::Minus1)?;
        let q_embed = q.transpose(1, 2)?.flatten(0, 1)?;
        let k_embed = k.transpose(1, 2)?.flatten(0, 1)?;
        hanzo_quant::rotary::apply_rotary_inplace(&q_embed, &k_embed, &cos, &sin, is_gpt_neox)?;
        let mut q = q_embed
            .reshape((batch, seq_len, qh, n_embd))?
            .transpose(1, 2)?;
        let mut k = k_embed
            .reshape((batch, seq_len, k.dim(1)?, n_embd))?
            .transpose(1, 2)?;
        if !crate::using_flash_attn() {
            q = q.contiguous()?;
            k = k.contiguous()?;
        }
        return Ok((q, k));
    }

    if seqlen_offsets.len() == 1 {
        Ok((
            rope(&q.contiguous()?, &cos, &sin)?,
            rope(&k.contiguous()?, &cos, &sin)?,
        ))
    } else {
        let mut q_embeds = Vec::with_capacity(batch);
        let mut k_embeds = Vec::with_capacity(batch);
        for seq_idx in 0..batch {
            let cos = cos.narrow(0, seq_idx * seq_len, seq_len)?;
            let sin = sin.narrow(0, seq_idx * seq_len, seq_len)?;
            q_embeds.push(rope(
                &q.i(seq_idx)?.unsqueeze(0)?.contiguous()?,
                &cos,
                &sin,
            )?);
            k_embeds.push(rope(
                &k.i(seq_idx)?.unsqueeze(0)?.contiguous()?,
                &cos,
                &sin,
            )?);
        }
        Ok((Tensor::cat(&q_embeds, 0)?, Tensor::cat(&k_embeds, 0)?))
    }
}

#[allow(clippy::too_many_arguments)]
pub fn q_rms_norm_rope(
    q: &Tensor,
    q_weight: &Tensor,
    q_eps: f64,
    cos_cache: &Tensor,
    sin_cache: &Tensor,
    is_gpt_neox: bool,
    seqlen_offsets: &[usize],
) -> Result<Tensor> {
    let (batch, _qh, seq_len, _head_dim) = q.dims4()?;
    let (cos, sin) = selected_rope_cache(cos_cache, sin_cache, batch, seq_len, seqlen_offsets)?;

    #[cfg(feature = "cuda")]
    if let Some((q, None)) = crate::ops::try_cuda_qk_rms_norm_rope(
        q,
        None,
        q_weight,
        None,
        q_eps as f32,
        q_eps as f32,
        &cos,
        &sin,
        is_gpt_neox,
    )? {
        return Ok(q);
    }

    let rope = if is_gpt_neox {
        hanzo_nn::rotary_emb::rope
    } else {
        hanzo_nn::rotary_emb::rope_i
    };
    let q = hanzo_nn::ops::rms_norm(&q.contiguous()?, q_weight, q_eps as f32)?;
    if seqlen_offsets.len() == 1 {
        rope(&q.contiguous()?, &cos, &sin)
    } else {
        let mut q_embeds = Vec::with_capacity(batch);
        for seq_idx in 0..batch {
            let cos = cos.narrow(0, seq_idx * seq_len, seq_len)?;
            let sin = sin.narrow(0, seq_idx * seq_len, seq_len)?;
            q_embeds.push(rope(
                &q.i(seq_idx)?.unsqueeze(0)?.contiguous()?,
                &cos,
                &sin,
            )?);
        }
        Tensor::cat(&q_embeds, 0)
    }
}

#[allow(clippy::too_many_arguments)]
pub fn qkv_rms_norm_rope_positions(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    q_weight: &Tensor,
    k_weight: &Tensor,
    v_weight: &Tensor,
    q_eps: f64,
    k_eps: f64,
    v_eps: f64,
    cos_cache: &Tensor,
    sin_cache: &Tensor,
    is_gpt_neox: bool,
    positions: &Tensor,
) -> Result<(Tensor, Tensor, Tensor)> {
    #[cfg(feature = "cuda")]
    if let Some((q, k, v)) = crate::ops::try_cuda_qkv_rms_norm_rope_positions(
        q,
        k,
        v,
        q_weight,
        k_weight,
        v_weight,
        q_eps as f32,
        k_eps as f32,
        v_eps as f32,
        cos_cache,
        sin_cache,
        positions,
        is_gpt_neox,
    )? {
        return Ok((q, k, v));
    }

    let q = hanzo_nn::ops::rms_norm(&q.contiguous()?, q_weight, q_eps as f32)?;
    let k = hanzo_nn::ops::rms_norm(&k.contiguous()?, k_weight, k_eps as f32)?;
    let v = hanzo_nn::ops::rms_norm(&v.contiguous()?, v_weight, v_eps as f32)?;
    let (q, k) = apply_rotary_positions_qk(&q, &k, cos_cache, sin_cache, positions, is_gpt_neox)?;
    Ok((q, k, v))
}

#[allow(clippy::too_many_arguments)]
pub fn q_rms_norm_rope_positions(
    q: &Tensor,
    q_weight: &Tensor,
    q_eps: f64,
    cos_cache: &Tensor,
    sin_cache: &Tensor,
    is_gpt_neox: bool,
    positions: &Tensor,
) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    if let Some((q, None)) = crate::ops::try_cuda_qk_rms_norm_rope_positions(
        q,
        None,
        q_weight,
        None,
        q_eps as f32,
        q_eps as f32,
        cos_cache,
        sin_cache,
        positions,
        is_gpt_neox,
    )? {
        return Ok(q);
    }

    let q = hanzo_nn::ops::rms_norm(&q.contiguous()?, q_weight, q_eps as f32)?;
    apply_rotary_positions_q(&q, cos_cache, sin_cache, positions, is_gpt_neox)
}

#[allow(clippy::too_many_arguments)]
pub fn qk_rms_norm_rope_positions(
    q: &Tensor,
    k: &Tensor,
    q_weight: &Tensor,
    k_weight: &Tensor,
    q_eps: f64,
    k_eps: f64,
    cos_cache: &Tensor,
    sin_cache: &Tensor,
    is_gpt_neox: bool,
    positions: &Tensor,
) -> Result<(Tensor, Tensor)> {
    #[cfg(feature = "cuda")]
    if let Some((q, Some(k))) = crate::ops::try_cuda_qk_rms_norm_rope_positions(
        q,
        Some(k),
        q_weight,
        Some(k_weight),
        q_eps as f32,
        k_eps as f32,
        cos_cache,
        sin_cache,
        positions,
        is_gpt_neox,
    )? {
        return Ok((q, k));
    }

    // ROCm: one fused kernel does q/k RMSNorm + RoPE (vs two rms_norm launches + the rope launch).
    #[cfg(feature = "rocm")]
    if let Some(qk) = rocm_qk_rms_norm_rope_positions(
        q,
        k,
        q_weight,
        k_weight,
        q_eps as f32,
        k_eps as f32,
        cos_cache,
        sin_cache,
        positions,
        is_gpt_neox,
    )? {
        return Ok(qk);
    }

    let q = hanzo_nn::ops::rms_norm(&q.contiguous()?, q_weight, q_eps as f32)?;
    let k = hanzo_nn::ops::rms_norm(&k.contiguous()?, k_weight, k_eps as f32)?;

    // Device dispatch (ROCm-native fused / on-device gather / CPU custom op) lives
    // in `apply_rotary_positions_qk`, shared by every rope-positions caller.
    apply_rotary_positions_qk(&q, &k, cos_cache, sin_cache, positions, is_gpt_neox)
}

#[cfg(feature = "rocm")]
static FORCE_UNFUSED_QK_NORM_ROPE: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Test-only: force the unfused rms_norm + rope chain so the numeric oracle can gate the fused kernel
/// against it. Never set in production.
#[cfg(feature = "rocm")]
pub fn set_force_unfused_qk_norm_rope(force: bool) {
    FORCE_UNFUSED_QK_NORM_ROPE.store(force, std::sync::atomic::Ordering::Relaxed);
}

/// ROCm fused q/k RMSNorm + positions-RoPE (one kernel). Applies only when positions are per-sequence
/// start offsets (length == batch, the decode/prefill graph path) and head_dim is even <= 1024; other
/// shapes (or the test-only force-unfused flag) return None so the caller runs the unfused rms_norm + rope.
#[cfg(feature = "rocm")]
#[allow(clippy::too_many_arguments)]
fn rocm_qk_rms_norm_rope_positions(
    q: &Tensor,
    k: &Tensor,
    q_weight: &Tensor,
    k_weight: &Tensor,
    q_eps: f32,
    k_eps: f32,
    cos_cache: &Tensor,
    sin_cache: &Tensor,
    positions: &Tensor,
    is_gpt_neox: bool,
) -> Result<Option<(Tensor, Tensor)>> {
    use hanzo_ml::Storage;
    if !q.device().is_rocm()
        || FORCE_UNFUSED_QK_NORM_ROPE.load(std::sync::atomic::Ordering::Relaxed)
    {
        return Ok(None);
    }
    let (batch, _q_heads, _seq_len, head_dim) = q.dims4()?;
    if head_dim % 2 != 0 || head_dim > 1024 {
        return Ok(None);
    }
    let positions = positions.to_dtype(DType::U32)?;
    if positions.dims1()? != batch {
        return Ok(None);
    }
    if q_weight.dtype() != q.dtype() || k_weight.dtype() != q.dtype() || k.dtype() != q.dtype() {
        return Ok(None);
    }
    // The fused kernel reads q/k/weights/cos/sin through ONE dtype (it dispatches on q's storage
    // slice). The rope cos/sin cache is built in F32 while q is the half compute dtype, so match the
    // cache to q here rather than bail — bailing would silently drop every GGUF MoE decode onto the
    // unfused path, and the kernel itself hard-errors on the mismatch.
    let cos_cache = &cos_cache.to_dtype(q.dtype())?;
    let sin_cache = &sin_cache.to_dtype(q.dtype())?;
    let q = q.contiguous()?;
    let k = k.contiguous()?;
    let q_weight = q_weight.contiguous()?;
    let k_weight = k_weight.contiguous()?;
    let cos_cache = cos_cache.contiguous()?;
    let sin_cache = sin_cache.contiguous()?;

    let (q_s, q_l) = q.storage_and_layout();
    let (k_s, k_l) = k.storage_and_layout();
    let (qw_s, _) = q_weight.storage_and_layout();
    let (kw_s, _) = k_weight.storage_and_layout();
    let (cos_s, cos_l) = cos_cache.storage_and_layout();
    let (sin_s, sin_l) = sin_cache.storage_and_layout();
    let (pos_s, pos_l) = positions.storage_and_layout();
    let (
        Storage::Rocm(q_s),
        Storage::Rocm(k_s),
        Storage::Rocm(qw_s),
        Storage::Rocm(kw_s),
        Storage::Rocm(cos_s),
        Storage::Rocm(sin_s),
        Storage::Rocm(pos_s),
    ) = (&*q_s, &*k_s, &*qw_s, &*kw_s, &*cos_s, &*sin_s, &*pos_s)
    else {
        return Ok(None);
    };

    let (q_out, k_out) = q_s.rope_norm_positions(
        q_l,
        k_s,
        k_l,
        qw_s,
        kw_s,
        q_eps,
        k_eps,
        cos_s,
        cos_l,
        sin_s,
        sin_l,
        pos_s,
        pos_l,
        is_gpt_neox,
    )?;
    Ok(Some((
        Tensor::from((Storage::Rocm(q_out), q_l.shape().clone())),
        Tensor::from((Storage::Rocm(k_out), k_l.shape().clone())),
    )))
}

/// Native on-device ROCm positions-aware RoPE for q and k. Computes per-token cache rows
/// (positions[batch_idx] + seq_idx) IN-KERNEL from the device `positions` tensor, so there
/// is no host index build / GPU round-trip. `cos_cache`/`sin_cache` are the full
/// `[max_pos, head_dim/2]` tables. Numerically matches `rope_positions_via_gather`.
#[cfg(feature = "rocm")]
fn rocm_rope_positions_qk(
    q: &Tensor,
    k: &Tensor,
    cos_cache: &Tensor,
    sin_cache: &Tensor,
    positions: &Tensor,
    is_gpt_neox: bool,
) -> Result<(Tensor, Tensor)> {
    use hanzo_ml::Storage;

    let (batch, _q_heads, seq_len, _head_dim) = q.dims4()?;
    let q = q.contiguous()?;
    let k = k.contiguous()?;
    let cos_cache = cos_cache.contiguous()?;
    let sin_cache = sin_cache.contiguous()?;
    let positions = positions.to_dtype(DType::U32)?;
    let n_pos = positions.dims1()?;
    if n_pos != batch {
        // The kernel expects per-sequence start offsets (length == batch). Other callers may
        // already pass per-token indices; fall back to the gather path for those.
        return rope_positions_via_gather(&q, &k, &cos_cache, &sin_cache, &positions, is_gpt_neox);
    }
    let _ = seq_len;

    let (q_s, q_l) = q.storage_and_layout();
    let (k_s, k_l) = k.storage_and_layout();
    let (cos_s, cos_l) = cos_cache.storage_and_layout();
    let (sin_s, sin_l) = sin_cache.storage_and_layout();
    let (pos_s, pos_l) = positions.storage_and_layout();
    let (
        Storage::Rocm(q_s),
        Storage::Rocm(k_s),
        Storage::Rocm(cos_s),
        Storage::Rocm(sin_s),
        Storage::Rocm(pos_s),
    ) = (&*q_s, &*k_s, &*cos_s, &*sin_s, &*pos_s)
    else {
        hanzo_ml::bail!("rocm_rope_positions_qk requires ROCm tensors");
    };

    let (q_out, k_out) = q_s.rope_positions(
        q_l,
        k_s,
        k_l,
        cos_s,
        cos_l,
        sin_s,
        sin_l,
        pos_s,
        pos_l,
        is_gpt_neox,
    )?;
    Ok((
        Tensor::from((Storage::Rocm(q_out), q_l.shape().clone())),
        Tensor::from((Storage::Rocm(k_out), k_l.shape().clone())),
    ))
}

/// Build the per-token cos/sin rows for positions-aware RoPE by `index_select`ing
/// the live rows from a DEVICE `positions` tensor — the one piece shared by the
/// q-only and q+k gather paths. `positions` is either per-sequence start offsets
/// (length == batch; expanded to `positions[b] + seq_idx`, matching the CPU path's
/// cache indexing) or already per-token indices (length == batch*seq_len). Returns
/// the batched `[batch, seq_len, head_dim/2]` cos/sin so the `rope` op applies a
/// per-batch stride (matches `selected_rope_cache`).
fn gather_rope_cos_sin(
    cos_cache: &Tensor,
    sin_cache: &Tensor,
    positions: &Tensor,
    batch: usize,
    seq_len: usize,
) -> Result<(Tensor, Tensor)> {
    let positions = positions.to_dtype(DType::U32)?;
    let n_pos = positions.dims1()?;
    // `positions` is already a per-token index list when its length is batch*seq_len.
    // This includes the decode case (seq_len == 1), where the per-sequence offsets ARE
    // the per-token positions. Check it FIRST so decode uses the device tensor directly:
    // the alternative offset->offset+s expansion below does a DtoH (`to_vec1`) + HtoD
    // (`from_vec`) host round-trip, which a captured CUDA decode graph cannot replay
    // (the DtoH yields stale data under capture, so the HtoD index bytes miss the graph
    // HtoD cache). Numerically identical for seq_len == 1 (off + 0 == off); only the
    // genuine multi-token prefill (n_pos == batch, seq_len > 1) takes the host path,
    // and prefill is never captured.
    let idx = if n_pos == batch * seq_len {
        positions
    } else if n_pos == batch {
        let offsets = positions.to_vec1::<u32>()?;
        let mut idx = Vec::with_capacity(batch * seq_len);
        for off in offsets {
            for s in 0..seq_len as u32 {
                idx.push(off + s);
            }
        }
        Tensor::from_vec(idx, batch * seq_len, cos_cache.device())?
    } else {
        hanzo_ml::bail!("RoPE positions length {n_pos} != batch ({batch}) or batch*seq_len");
    };
    let cos = cos_cache.index_select(&idx, 0)?;
    let sin = sin_cache.index_select(&idx, 0)?;
    let half = cos.dim(D::Minus1)?;
    Ok((
        cos.reshape((batch, seq_len, half))?,
        sin.reshape((batch, seq_len, half))?,
    ))
}

/// The standard (non-fused) `rope` op selector: NeoX (rotate-half) vs GPT-J interleaved.
#[inline]
fn rope_fn(is_gpt_neox: bool) -> fn(&Tensor, &Tensor, &Tensor) -> Result<Tensor> {
    if is_gpt_neox {
        hanzo_nn::rotary_emb::rope
    } else {
        hanzo_nn::rotary_emb::rope_i
    }
}

/// On-device positions-aware RoPE for q and k with no fused kernel: gather the live
/// cos/sin rows then dispatch the standard `rope` op. Numerically identical to the
/// host-offset `selected_rope_cache` path, but indices stay in device memory.
fn rope_positions_via_gather(
    q: &Tensor,
    k: &Tensor,
    cos_cache: &Tensor,
    sin_cache: &Tensor,
    positions: &Tensor,
    is_gpt_neox: bool,
) -> Result<(Tensor, Tensor)> {
    let (batch, _q_heads, seq_len, _head_dim) = q.dims4()?;
    let (cos, sin) = gather_rope_cos_sin(cos_cache, sin_cache, positions, batch, seq_len)?;
    let (cos, sin) = match_rope_dtype(cos, sin, q)?;
    let rope = rope_fn(is_gpt_neox);
    Ok((
        rope(&q.contiguous()?, &cos, &sin)?,
        rope(&k.contiguous()?, &cos, &sin)?,
    ))
}

// The external rope kernel is dtype-strict on the gather (CUDA) path -- unlike ROCm it has no
// rope_slow fallback -- so a native mixed-dtype ring (bf16/f16 activations, f32 rope cache) is
// rejected. Cast the gathered cos/sin rows to the activation dtype. No-op when they already match
// (f32 runs, or an f16/bf16 cache), and ROCm never reaches here (it returns via its own kernel).
fn match_rope_dtype(cos: Tensor, sin: Tensor, q: &Tensor) -> Result<(Tensor, Tensor)> {
    if cos.dtype() == q.dtype() {
        Ok((cos, sin))
    } else {
        Ok((cos.to_dtype(q.dtype())?, sin.to_dtype(q.dtype())?))
    }
}

/// Single-tensor variant of [`rope_positions_via_gather`] for the q-only RoPE path.
fn rope_positions_via_gather_q(
    q: &Tensor,
    cos_cache: &Tensor,
    sin_cache: &Tensor,
    positions: &Tensor,
    is_gpt_neox: bool,
) -> Result<Tensor> {
    let (batch, _q_heads, seq_len, _head_dim) = q.dims4()?;
    let (cos, sin) = gather_rope_cos_sin(cos_cache, sin_cache, positions, batch, seq_len)?;
    let (cos, sin) = match_rope_dtype(cos, sin, q)?;
    rope_fn(is_gpt_neox)(&q.contiguous()?, &cos, &sin)
}

#[allow(clippy::too_many_arguments)]
pub fn qk_rms_norm_mrope(
    q: &Tensor,
    k: &Tensor,
    q_weight: &Tensor,
    k_weight: &Tensor,
    q_eps: f64,
    k_eps: f64,
    cos: &Tensor,
    sin: &Tensor,
    is_gpt_neox: bool,
) -> Result<(Tensor, Tensor)> {
    let (_, _q_heads, _, head_dim) = q.dims4()?;
    let rot_width = cos.dim(D::Minus1)? * 2;

    #[cfg(feature = "cuda")]
    {
        let (batch, _, seq_len, _) = q.dims4()?;
        let cos_flat = match cos.dims() {
            [cos_batch, cos_seq, _] if *cos_batch == batch && *cos_seq == seq_len => {
                cos.reshape((batch * seq_len, ()))?
            }
            [cos_rows, _] if *cos_rows == seq_len || *cos_rows == batch * seq_len => cos.clone(),
            _ => hanzo_ml::bail!(
                "MRoPE cos shape {:?} is incompatible with q shape {:?}",
                cos.shape(),
                q.shape()
            ),
        };
        let sin_flat = match sin.dims() {
            [sin_batch, sin_seq, _] if *sin_batch == batch && *sin_seq == seq_len => {
                sin.reshape((batch * seq_len, ()))?
            }
            [sin_rows, _] if *sin_rows == seq_len || *sin_rows == batch * seq_len => sin.clone(),
            _ => hanzo_ml::bail!(
                "MRoPE sin shape {:?} is incompatible with q shape {:?}",
                sin.shape(),
                q.shape()
            ),
        };
        if let Some((q, Some(k))) = crate::ops::try_cuda_qk_rms_norm_rope(
            q,
            Some(k),
            q_weight,
            Some(k_weight),
            q_eps as f32,
            k_eps as f32,
            &cos_flat,
            &sin_flat,
            is_gpt_neox,
        )? {
            return Ok((q, k));
        }
    }

    let rope = if is_gpt_neox {
        hanzo_nn::rotary_emb::rope
    } else {
        hanzo_nn::rotary_emb::rope_i
    };
    let q = hanzo_nn::ops::rms_norm(&q.contiguous()?, q_weight, q_eps as f32)?;
    let k = hanzo_nn::ops::rms_norm(&k.contiguous()?, k_weight, k_eps as f32)?;
    if rot_width < head_dim {
        let q_rot = q.narrow(D::Minus1, 0, rot_width)?;
        let q_pass = q.narrow(D::Minus1, rot_width, head_dim - rot_width)?;
        let k_rot = k.narrow(D::Minus1, 0, rot_width)?;
        let k_pass = k.narrow(D::Minus1, rot_width, head_dim - rot_width)?;
        let q_rot = rope(&q_rot.contiguous()?, cos, sin)?;
        let k_rot = rope(&k_rot.contiguous()?, cos, sin)?;
        Ok((
            Tensor::cat(&[q_rot, q_pass], D::Minus1)?,
            Tensor::cat(&[k_rot, k_pass], D::Minus1)?,
        ))
    } else {
        Ok((
            rope(&q.contiguous()?, cos, sin)?,
            rope(&k.contiguous()?, cos, sin)?,
        ))
    }
}

impl RotaryEmbedding {
    pub fn new(
        base: f32,
        head_dim: usize,
        max_position_embeddings: usize,
        device: &Device,
        is_gpt_neox: bool,
        dtype: DType,
    ) -> Result<Self> {
        Self::new_yarn(
            base,
            head_dim,
            max_position_embeddings,
            None,
            device,
            is_gpt_neox,
            dtype,
        )
    }

    pub fn new_yarn(
        base: f32,
        head_dim: usize,
        max_position_embeddings: usize,
        yarn: Option<Yarn>,
        device: &Device,
        is_gpt_neox: bool,
        dtype: DType,
    ) -> Result<Self> {
        let inv_freq: Vec<_> = match yarn {
            Some(y) => y.inv_freq(base, head_dim),
            None => (0..head_dim)
                .step_by(2)
                .map(|i| 1f32 / base.powf(i as f32 / head_dim as f32))
                .collect(),
        };
        let inv_freq_len = inv_freq.len();
        let inv_freq = Tensor::from_vec(inv_freq, (1, inv_freq_len), device)?;
        let t = Tensor::arange(0u32, max_position_embeddings as u32, device)?
            .to_dtype(DType::F32)?
            .reshape((max_position_embeddings, 1))?;
        let freqs = t.matmul(&inv_freq)?;
        let scale = yarn.map_or(1.0f64, |y| y.mscale());
        let sin = (freqs.sin()? * scale)?.to_dtype(dtype)?;
        let cos = (freqs.cos()? * scale)?.to_dtype(dtype)?;

        Ok(Self {
            cos,
            sin,
            is_gpt_neox,
        })
    }

    pub fn get_cos_sin(&self) -> Result<(Tensor, Tensor)> {
        Ok((self.cos.clone(), self.sin.clone()))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_qk_norm(
        &self,
        q: &Tensor,
        k: &Tensor,
        q_weight: &Tensor,
        k_weight: &Tensor,
        q_eps: f64,
        k_eps: f64,
        seqlen_offsets: &[usize],
    ) -> Result<(Tensor, Tensor)> {
        qk_rms_norm_rope(
            q,
            k,
            q_weight,
            k_weight,
            q_eps,
            k_eps,
            &self.cos,
            &self.sin,
            self.is_gpt_neox,
            seqlen_offsets,
        )
    }

    pub fn forward_q_norm(
        &self,
        q: &Tensor,
        q_weight: &Tensor,
        q_eps: f64,
        seqlen_offsets: &[usize],
    ) -> Result<Tensor> {
        q_rms_norm_rope(
            q,
            q_weight,
            q_eps,
            &self.cos,
            &self.sin,
            self.is_gpt_neox,
            seqlen_offsets,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_qk_norm_positions(
        &self,
        q: &Tensor,
        k: &Tensor,
        q_weight: &Tensor,
        k_weight: &Tensor,
        q_eps: f64,
        k_eps: f64,
        positions: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        qk_rms_norm_rope_positions(
            q,
            k,
            q_weight,
            k_weight,
            q_eps,
            k_eps,
            &self.cos,
            &self.sin,
            self.is_gpt_neox,
            positions,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_qkv_norm_positions(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        q_weight: &Tensor,
        k_weight: &Tensor,
        v_weight: &Tensor,
        q_eps: f64,
        k_eps: f64,
        v_eps: f64,
        positions: &Tensor,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        qkv_rms_norm_rope_positions(
            q,
            k,
            v,
            q_weight,
            k_weight,
            v_weight,
            q_eps,
            k_eps,
            v_eps,
            &self.cos,
            &self.sin,
            self.is_gpt_neox,
            positions,
        )
    }

    pub fn forward_q_norm_positions(
        &self,
        q: &Tensor,
        q_weight: &Tensor,
        q_eps: f64,
        positions: &Tensor,
    ) -> Result<Tensor> {
        q_rms_norm_rope_positions(
            q,
            q_weight,
            q_eps,
            &self.cos,
            &self.sin,
            self.is_gpt_neox,
            positions,
        )
    }

    pub fn forward_positions(
        &self,
        q: &Tensor,
        k: &Tensor,
        positions: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        apply_rotary_positions_qk(q, k, &self.cos, &self.sin, positions, self.is_gpt_neox)
    }

    pub fn forward_q_positions(&self, q: &Tensor, positions: &Tensor) -> Result<Tensor> {
        apply_rotary_positions_q(q, &self.cos, &self.sin, positions, self.is_gpt_neox)
    }

    pub fn new_partial(
        base: f32,
        rot_dim: usize,
        max_position_embeddings: usize,
        device: &Device,
        is_gpt_neox: bool,
        dtype: DType,
    ) -> Result<Self> {
        let inv_freq: Vec<_> = (0..rot_dim)
            .step_by(2)
            .map(|i| 1f32 / base.powf(i as f32 / rot_dim as f32))
            .collect();
        let inv_freq_len = inv_freq.len();
        let inv_freq = Tensor::from_vec(inv_freq, (1, inv_freq_len), device)?;
        let t = Tensor::arange(0u32, max_position_embeddings as u32, device)?
            .to_dtype(DType::F32)?
            .reshape((max_position_embeddings, 1))?;
        let freqs = t.matmul(&inv_freq)?;
        let sin = freqs.sin()?.to_dtype(dtype)?;
        let cos = freqs.cos()?.to_dtype(dtype)?;

        Ok(Self {
            cos,
            sin,
            is_gpt_neox,
        })
    }

    pub fn forward(
        &self,
        q: &Tensor,
        k: &Tensor,
        seqlen_offsets: &[usize],
    ) -> Result<(Tensor, Tensor)> {
        let (b_sz, qh, seq_len, n_embd) = q.dims4()?;
        let (_b_sz, kh, _seq_len, __n_embd) = k.dims4()?;

        let rope = if self.is_gpt_neox {
            hanzo_nn::rotary_emb::rope
        } else {
            hanzo_nn::rotary_emb::rope_i
        };

        if cfg!(feature = "cuda") && qh == kh {
            let (cos, sin) = if seqlen_offsets.len() == 1 {
                (
                    self.cos.narrow(0, seqlen_offsets[0], seq_len)?,
                    self.sin.narrow(0, seqlen_offsets[0], seq_len)?,
                )
            } else {
                let mut cos_s = Vec::new();
                let mut sin_s = Vec::new();
                for offset in seqlen_offsets {
                    cos_s.push(self.cos.narrow(0, *offset, seq_len)?);
                    sin_s.push(self.sin.narrow(0, *offset, seq_len)?);
                }
                (Tensor::cat(&cos_s, 0)?, Tensor::cat(&sin_s, 0)?)
            };
            // The f32 rope cache is dtype-strict against the (now single-dtype) bf16/f16 query; match
            // it so the single-dtype residual path feeds a consistent dtype, like `qk_rms_norm_rope`.
            let (cos, sin) = match_rope_dtype(cos, sin, q)?;

            let q_embed = q.transpose(1, 2)?.flatten(0, 1)?;
            let k_embed = k.transpose(1, 2)?.flatten(0, 1)?;
            hanzo_quant::rotary::apply_rotary_inplace(
                &q_embed,
                &k_embed,
                &cos,
                &sin,
                self.is_gpt_neox,
            )?;
            let mut q = q_embed
                .reshape((b_sz, seq_len, qh, n_embd))?
                .transpose(1, 2)?;
            let mut k = k_embed
                .reshape((b_sz, seq_len, kh, n_embd))?
                .transpose(1, 2)?;
            if !crate::using_flash_attn() {
                q = q.contiguous()?;
                k = k.contiguous()?;
            }
            Ok((q, k))
        } else if seqlen_offsets.len() == 1 {
            let cos = self.cos.narrow(0, seqlen_offsets[0], seq_len)?;
            let sin = self.sin.narrow(0, seqlen_offsets[0], seq_len)?;
            let (cos, sin) = match_rope_dtype(cos, sin, q)?;
            let q_embed = rope(&q.contiguous()?, &cos, &sin)?;
            let k_embed = rope(&k.contiguous()?, &cos, &sin)?;
            Ok((q_embed, k_embed))
        } else {
            let mut q_embeds = Vec::new();
            let mut k_embeds = Vec::new();
            for (i, offset) in seqlen_offsets.iter().enumerate() {
                let cos = self.cos.narrow(0, *offset, seq_len)?;
                let sin = self.sin.narrow(0, *offset, seq_len)?;
                let (cos, sin) = match_rope_dtype(cos, sin, q)?;
                let q_embed = rope(&q.i(i)?.unsqueeze(0)?.contiguous()?, &cos, &sin)?;
                let k_embed = rope(&k.i(i)?.unsqueeze(0)?.contiguous()?, &cos, &sin)?;
                q_embeds.push(q_embed);
                k_embeds.push(k_embed);
            }
            Ok((Tensor::cat(&q_embeds, 0)?, Tensor::cat(&k_embeds, 0)?))
        }
    }

    pub fn forward_q(&self, q: &Tensor, seqlen_offsets: &[usize]) -> Result<Tensor> {
        let (_b_sz, _qh, seq_len, _n_embd) = q.dims4()?;
        let rope = if self.is_gpt_neox {
            hanzo_nn::rotary_emb::rope
        } else {
            hanzo_nn::rotary_emb::rope_i
        };
        if seqlen_offsets.len() == 1 {
            let cos = self.cos.narrow(0, seqlen_offsets[0], seq_len)?;
            let sin = self.sin.narrow(0, seqlen_offsets[0], seq_len)?;
            rope(&q.contiguous()?, &cos, &sin)
        } else {
            let mut q_embeds = Vec::new();
            for (i, offset) in seqlen_offsets.iter().enumerate() {
                let cos = self.cos.narrow(0, *offset, seq_len)?;
                let sin = self.sin.narrow(0, *offset, seq_len)?;
                q_embeds.push(rope(&q.i(i)?.unsqueeze(0)?.contiguous()?, &cos, &sin)?);
            }
            Tensor::cat(&q_embeds, 0)
        }
    }
}

/// GPT-OSS style rotary embedding with YARN scaling support.
/// Uses chunked/GPT-NeoX style rotation and applies attention scaling.
#[derive(Debug, Clone)]
pub struct GptOssRotaryEmbedding {
    rotary: RotaryEmbedding,
}

impl GptOssRotaryEmbedding {
    /// Create a new GPT-OSS rotary embedding with YARN scaling.
    ///
    /// # Arguments
    /// * `base` - Base frequency for RoPE
    /// * `head_dim` - Dimension of each attention head
    /// * `max_position_embeddings` - Maximum sequence length
    /// * `factor` - YARN scaling factor
    /// * `original_max_position_embeddings` - Original max positions before scaling
    /// * `beta_fast` - YARN beta_fast parameter
    /// * `beta_slow` - YARN beta_slow parameter
    /// * `truncate` - Whether to truncate correction dimensions
    /// * `device` - Device to create tensors on
    /// * `dtype` - Data type for the embeddings
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        base: f64,
        head_dim: usize,
        max_position_embeddings: usize,
        factor: f64,
        original_max_position_embeddings: usize,
        beta_fast: f64,
        beta_slow: f64,
        truncate: bool,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        let dim = head_dim;

        // Compute attention scale: 0.1 * ln(factor) + 1.0 for YARN
        let attention_scale = (0.1 * factor.ln() + 1.0) as f32;

        // Helper: find correction dimension based on number of rotations
        // HF: (dim * log(max_pos / (num_rotations * 2 * pi))) / (2 * log(base))
        let find_correction_dim = |num_rotations: f64| -> f64 {
            (dim as f64
                * (original_max_position_embeddings as f64
                    / (num_rotations * 2.0 * std::f64::consts::PI))
                    .ln())
                / (2.0 * base.ln())
        };

        // Find correction range based on beta_fast and beta_slow
        let mut low = find_correction_dim(beta_fast);
        let mut high = find_correction_dim(beta_slow);
        if truncate {
            low = low.floor();
            high = high.ceil();
        }
        low = low.max(0.0);
        high = high.min((dim - 1) as f64);

        // Compute base inverse frequencies
        let half_dim = dim / 2;
        let inv_freq_extrapolation: Vec<f64> = (0..dim)
            .step_by(2)
            .map(|i| 1.0 / base.powf(i as f64 / dim as f64))
            .collect();
        let inv_freq_interpolation: Vec<f64> =
            inv_freq_extrapolation.iter().map(|f| f / factor).collect();

        // Linear ramp factor over dimension indices
        let inv_freq: Vec<f64> = (0..half_dim)
            .map(|i| {
                let range = if (high - low).abs() < 0.001 {
                    0.001
                } else {
                    high - low
                };
                let linear = (i as f64 - low) / range;
                let ramp = linear.clamp(0.0, 1.0);
                inv_freq_interpolation[i] * ramp + inv_freq_extrapolation[i] * (1.0 - ramp)
            })
            .collect();

        let inv_freq_len = inv_freq.len();
        let inv_freq_tensor = Tensor::from_vec(
            inv_freq.iter().map(|&x| x as f32).collect::<Vec<_>>(),
            (1, inv_freq_len),
            device,
        )?;

        let t = Tensor::arange(0u32, max_position_embeddings as u32, device)?
            .to_dtype(DType::F32)?
            .reshape((max_position_embeddings, 1))?;

        let freqs = t.matmul(&inv_freq_tensor)?;

        // Apply attention scale to sin/cos (matches HF transformers behavior)
        let sin = (freqs.sin()? * attention_scale as f64)?.to_dtype(dtype)?;
        let cos = (freqs.cos()? * attention_scale as f64)?.to_dtype(dtype)?;

        Ok(Self {
            rotary: RotaryEmbedding {
                cos,
                sin,
                is_gpt_neox: true,
            },
        })
    }

    pub fn forward(
        &self,
        q: &Tensor,
        k: &Tensor,
        seqlen_offsets: &[usize],
    ) -> Result<(Tensor, Tensor)> {
        self.rotary.forward(q, k, seqlen_offsets)
    }

    pub fn forward_positions(
        &self,
        q: &Tensor,
        k: &Tensor,
        positions: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        self.rotary.forward_positions(q, k, positions)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Deserialize, Serialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum Activation {
    #[default]
    #[serde(alias = "gelu")]
    Gelu,
    #[serde(alias = "gelu_new")]
    NewGelu,
    Relu,
    Relu2,
    Relu6,
    Silu,
    Sigmoid,
    HardSigmoid,
    Swiglu,
    Swish,
    HardSwish,
    Elu(f64),
    LeakyRelu(f64),
    #[serde(alias = "gelu_pytorch_tanh")]
    GeluPytorchTanh,
    QuickGelu,
}

impl Module for Activation {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        match self {
            Self::Gelu => xs.gelu_erf(),
            // https://github.com/huggingface/transformers/blob/12f043eaeaabfef6f6efea411d98e6f6d3c094b7/src/transformers/activations.py#L49-L78
            Self::NewGelu => xs.gelu(),
            Self::Relu => xs.relu(),
            Self::Relu2 => xs.relu()?.sqr(),
            Self::Relu6 => xs.clamp(0f32, 6f32),
            Self::Silu => xs.silu(),
            Self::Sigmoid => hanzo_nn::ops::sigmoid(xs),
            Self::HardSigmoid => hanzo_nn::ops::hard_sigmoid(xs),
            Self::Swiglu => hanzo_nn::ops::swiglu(xs),
            Self::Swish => xs * hanzo_nn::ops::sigmoid(xs)?,
            Self::HardSwish => xs * hanzo_nn::ops::hard_sigmoid(xs)?,
            &Self::Elu(alpha) => xs.elu(alpha),
            &Self::LeakyRelu(negative_slope) => hanzo_nn::ops::leaky_relu(xs, negative_slope),
            Self::GeluPytorchTanh => xs.gelu(),
            Self::QuickGelu => xs * hanzo_nn::ops::sigmoid(&(xs * 1.702f64)?),
        }
    }
}

impl TryInto<hanzo_nn::Activation> for Activation {
    type Error = hanzo_ml::Error;

    fn try_into(self) -> Result<hanzo_nn::Activation> {
        match self {
            Self::Gelu => Ok(hanzo_nn::Activation::Gelu),
            Self::Relu => Ok(hanzo_nn::Activation::Relu),
            Self::Silu => Ok(hanzo_nn::Activation::Silu),
            Self::NewGelu => Ok(hanzo_nn::Activation::NewGelu),
            Self::Relu2 => Ok(hanzo_nn::Activation::Relu2),
            Self::Relu6 => Ok(hanzo_nn::Activation::Relu6),
            Self::Sigmoid => Ok(hanzo_nn::Activation::Sigmoid),
            Self::HardSigmoid => Ok(hanzo_nn::Activation::HardSigmoid),
            Self::Swiglu => Ok(hanzo_nn::Activation::Swiglu),
            Self::Swish => Ok(hanzo_nn::Activation::Swish),
            Self::HardSwish => Ok(hanzo_nn::Activation::HardSwish),
            Self::Elu(x) => Ok(hanzo_nn::Activation::Elu(x)),
            Self::LeakyRelu(x) => Ok(hanzo_nn::Activation::LeakyRelu(x)),
            Self::GeluPytorchTanh => Ok(hanzo_nn::Activation::GeluPytorchTanh),
            Self::QuickGelu => hanzo_ml::bail!("No mapping to hanzo_nn for QuickGelu"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Conv3dConfig {
    pub padding: usize,
    pub stride: usize,
    pub dilation: usize,
    pub groups: usize,
}

impl Default for Conv3dConfig {
    fn default() -> Self {
        Self {
            padding: 0,
            stride: 1,
            dilation: 1,
            groups: 1,
        }
    }
}

pub struct Conv3dNoBias {
    conv2d_1: Conv2d,
    conv2d_2: Conv2d,
}

impl Conv3dNoBias {
    pub fn new(
        in_channels: usize,
        out_channels: usize,
        kernel_sizes: [usize; 3],
        cfg: Conv3dConfig,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let expected_shape = (
            out_channels,
            in_channels / cfg.groups,
            kernel_sizes[0],
            kernel_sizes[1],
            kernel_sizes[2],
        );
        // MLX format has channels-last: (out, temporal, h, w, in)
        // PyTorch format has channels-first: (out, in, temporal, h, w)
        let mlx_shape = (
            out_channels,
            kernel_sizes[0],
            kernel_sizes[1],
            kernel_sizes[2],
            in_channels / cfg.groups,
        );
        let ws = if vb.contains_tensor("weight") {
            // Try to load with expected shape first, if it fails try MLX shape and permute
            match vb.get(expected_shape, "weight") {
                Ok(ws) => ws,
                Err(_) => {
                    // Try MLX format and permute from (out, t, h, w, in) to (out, in, t, h, w)
                    let ws = vb.get(mlx_shape, "weight")?;
                    ws.permute((0, 4, 1, 2, 3))?
                }
            }
        } else {
            vb.get(expected_shape, "weight")?
        };

        // Split on temporal dimension
        // https://github.com/pytorch/pytorch/issues/139066

        let w1 = ws.i((.., .., 0, .., ..))?;
        let w2 = ws.i((.., .., 1, .., ..))?;

        let cfg = Conv2dConfig {
            padding: cfg.padding,
            stride: cfg.stride,
            dilation: cfg.dilation,
            groups: cfg.groups,
            cudnn_fwd_algo: None,
        };

        Ok(Self {
            conv2d_1: Conv2d::new(w1.contiguous()?, None, cfg),
            conv2d_2: Conv2d::new(w2.contiguous()?, None, cfg),
        })
    }

    pub fn weight(&self) -> Result<Tensor> {
        let w1 = self.conv2d_1.weight().clone().unsqueeze(2)?;
        let w2 = self.conv2d_2.weight().clone().unsqueeze(2)?;
        Tensor::cat(&[w1, w2], 2)
    }
}

impl Module for Conv3dNoBias {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let xs1 = xs.i((.., .., 0, .., ..))?;
        let xs2 = xs.i((.., .., 1, .., ..))?;

        (Convolution.forward_2d(&self.conv2d_1, &xs1)?
            + Convolution.forward_2d(&self.conv2d_2, &xs2)?)?
        .unsqueeze(2)
    }
}

pub trait TensorInfExtend {
    fn is_inf(&self) -> Result<Self>
    where
        Self: Sized;
    fn any(&self) -> Result<bool>;
}

impl TensorInfExtend for Tensor {
    fn is_inf(&self) -> Result<Self> {
        self.broadcast_eq(&Tensor::new(f32::INFINITY, self.device())?.to_dtype(self.dtype())?)
    }

    fn any(&self) -> Result<bool> {
        let sum = self.sum_all()?;
        match self.dtype() {
            DType::U8 => Ok(sum.to_scalar::<u8>()? == 0),
            DType::U32 => Ok(sum.to_scalar::<u32>()? == 0),
            DType::I16 => Ok(sum.to_scalar::<i16>()? == 0),
            DType::I32 => Ok(sum.to_scalar::<i32>()? == 0),
            DType::I64 => Ok(sum.to_scalar::<i64>()? == 0),
            DType::F16 => Ok(sum.to_scalar::<half::f16>()? == half::f16::from_f32_const(0.)),
            DType::BF16 => Ok(sum.to_scalar::<half::bf16>()? == half::bf16::from_f32_const(0.)),
            DType::F32 => Ok(sum.to_scalar::<f32>()? == 0.),
            DType::F64 => Ok(sum.to_scalar::<f64>()? == 0.),
            DType::F8E4M3 => Ok(sum.to_scalar::<F8E4M3>()? == F8E4M3::ZERO),
            _ => {
                hanzo_ml::bail!("dtype {:?} is not supported with .any", self.dtype())
            }
        }
    }
}

pub fn clamp_for_f16(xs: &Tensor) -> Result<Tensor> {
    let mut max = match xs.dtype() {
        DType::U8 => u8::MAX as f32 - 1000.,
        DType::U32 => u32::MAX as f32 - 1000.,
        DType::I16 => i16::MAX as f32 - 1000.,
        DType::I32 => i32::MAX as f32 - 1000.,
        DType::I64 => i64::MAX as f32 - 1000.,
        DType::F16 => half::f16::MAX.to_f32_const() - 1000.,
        DType::BF16 => half::bf16::MAX.to_f32_const() - 1000.,
        DType::F32 => f32::MAX - 1000.,
        DType::F64 => f64::MAX as f32 - 1000.,
        DType::F8E4M3 => F8E4M3::MAX.to_f32() - 1000.,
        _ => {
            hanzo_ml::bail!("dtype {:?} is not supported with clamp_for_f16", xs.dtype())
        }
    };
    if xs.is_inf()?.any()? {
        max -= 1000.;
    }
    xs.clamp(-max, max)
}

pub struct FloatInfo {
    /// Minimum representable value.
    pub min: f64,
    /// Maximum representable value.
    pub max: f64,
    /// The difference between 1.0 and the next smallest representable float larger than 1.0.
    pub eps: f64,
    pub dtype: DType,
}

pub trait GetFloatInfo {
    fn finfo(&self) -> Result<FloatInfo>;
}

impl GetFloatInfo for DType {
    fn finfo(&self) -> Result<FloatInfo> {
        let finfo = match self {
            Self::BF16 => FloatInfo {
                min: bf16::MIN.to_f64(),
                max: bf16::MAX.to_f64(),
                eps: bf16::EPSILON.to_f64(),
                dtype: DType::BF16,
            },
            Self::F16 => FloatInfo {
                min: f16::MIN.to_f64(),
                max: f16::MAX.to_f64(),
                eps: f16::EPSILON.to_f64(),
                dtype: DType::F16,
            },
            Self::F32 => FloatInfo {
                min: f32::MIN as f64,
                max: f32::MAX as f64,
                eps: f32::EPSILON as f64,
                dtype: DType::F32,
            },
            Self::F64 => FloatInfo {
                min: f64::MIN,
                max: f64::MAX,
                eps: f64::EPSILON,
                dtype: DType::F64,
            },
            Self::F8E4M3 => FloatInfo {
                min: F8E4M3::MIN.to_f64(),
                max: F8E4M3::MAX.to_f64(),
                eps: F8E4M3::EPSILON.to_f64(),
                dtype: DType::F8E4M3,
            },
            other => {
                hanzo_ml::bail!("Expected a float type for `GetFloatInfo`, got {other:?}");
            }
        };
        Ok(finfo)
    }
}

#[derive(Clone)]
pub struct Mlp {
    pub gate: Arc<dyn QuantMethod>,
    pub up: Arc<dyn QuantMethod>,
    pub down: Arc<dyn QuantMethod>,
    merged_gate_up: Option<crate::ops::MergedDenseProjection>,
    act: Activation,
    /// SwiGLU clamp limit (DeepSeek-V4); `None` = plain gated activation.
    swiglu_limit: Option<f32>,
    params: Vec<usize>,
}

impl Mlp {
    pub fn new(
        vb: ShardedVarBuilder,
        hidden_size: usize,
        intermediate_size: usize,
        quantization_config: &Option<QuantizedConfig>,
        hidden_act: Activation,
        comm: &Arc<hanzo_quant::Comm>,
    ) -> Result<Self> {
        let gate = ColumnParallelLayer::new(
            hidden_size,
            intermediate_size,
            quantization_config,
            false,
            comm,
            vb.pp("gate_proj"),
        )?;
        let up = ColumnParallelLayer::new(
            hidden_size,
            intermediate_size,
            quantization_config,
            false,
            comm,
            vb.pp("up_proj"),
        )?;
        let merged_gate_up = crate::ops::MergedDenseProjection::new(&[&*gate, &*up])?;

        Ok(Self {
            gate,
            up,
            down: RowParallelLayer::new(
                intermediate_size,
                hidden_size,
                quantization_config,
                false,
                comm,
                vb.pp("down_proj"),
            )?,
            merged_gate_up,
            act: hidden_act,
            swiglu_limit: None,
            params: vec![hidden_size, intermediate_size],
        })
    }

    pub fn new_merged(
        vb: ShardedVarBuilder,
        hidden_size: usize,
        intermediate_size: usize,
        chunks: usize,
        quantization_config: &Option<QuantizedConfig>,
        hidden_act: Activation,
        comm: &Arc<hanzo_quant::Comm>,
    ) -> Result<Self> {
        assert!(chunks == 2, "Only gate_up_proj merge is supported!");
        let gate_up_projs = ColumnParallelLayer::new_merged(
            hidden_size,
            intermediate_size * 2,
            2,
            quantization_config,
            false,
            comm,
            vb.pp("gate_up_proj"),
        )?;

        let gate = gate_up_projs[0].to_owned();
        let up = gate_up_projs[1].to_owned();
        let merged_gate_up = crate::ops::MergedDenseProjection::new(&[&*gate, &*up])?;

        Ok(Self {
            gate,
            up,
            down: RowParallelLayer::new(
                intermediate_size,
                hidden_size,
                quantization_config,
                false,
                comm,
                vb.pp("down_proj"),
            )?,
            merged_gate_up,
            act: hidden_act,
            swiglu_limit: None,
            params: vec![hidden_size, intermediate_size],
        })
    }

    /// Set the SwiGLU clamp limit (DeepSeek-V4). `None` leaves the plain gated activation.
    #[must_use]
    pub fn with_swiglu_limit(mut self, swiglu_limit: Option<f32>) -> Self {
        self.swiglu_limit = swiglu_limit;
        self
    }

    pub fn replicate(
        params: &[usize],
        vb: ShardedVarBuilder,
        act: Activation,
        comm: &Arc<hanzo_quant::Comm>,
    ) -> Result<Self> {
        Self::new(vb, params[0], params[1], &None, act, comm)
    }

    pub fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let res = if let Some(merged_gate_up) = &self.merged_gate_up {
            let mut gate_up = merged_gate_up.forward(xs)?.into_iter();
            let gate = gate_up.next().unwrap();
            let up = gate_up.next().unwrap();
            let (gate, up) = crate::ops::swiglu_clamp(&gate, &up, self.swiglu_limit)?;
            let inter = crate::ops::mul_and_act(&gate, &up, self.act)?;
            self.down.forward(&inter)?
        } else {
            crate::ops::quantized_ffn(
                xs,
                &*self.gate,
                &*self.up,
                &*self.down,
                self.act,
                self.swiglu_limit,
            )?
        };
        Ok(res)
    }
}

impl AnyMoeTrainableLayer for Mlp {}

impl MlpLayer for Mlp {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let res = self.forward(xs)?;
        Ok(res)
    }
    fn get_isq_layers(&mut self) -> Vec<&mut Arc<dyn QuantMethod>> {
        vec![&mut self.gate, &mut self.up, &mut self.down]
    }
    fn clone(&self) -> Box<dyn MlpLayer> {
        Box::new(Clone::clone(self))
    }
    fn get_params(&self) -> &[usize] {
        &self.params
    }
    fn hidden_act(&self) -> Activation {
        self.act
    }
    // gate, up, down
    fn new_added_delta(&self, deltas: Vec<Option<Tensor>>) -> Result<Box<dyn MlpLayer>> {
        let gate = if let Some(ref delta) = deltas[0] {
            self.gate.add_delta_w(delta)?
        } else {
            self.gate.clone()
        };
        let up = if let Some(ref delta) = deltas[1] {
            self.up.add_delta_w(delta)?
        } else {
            self.up.clone()
        };
        let down = if let Some(ref delta) = deltas[2] {
            self.down.add_delta_w(delta)?
        } else {
            self.down.clone()
        };

        let merged_gate_up = crate::ops::MergedDenseProjection::new(&[&*gate, &*up])?;

        Ok(Box::new(Self {
            gate,
            up,
            down,
            merged_gate_up,
            act: self.act,
            swiglu_limit: self.swiglu_limit,
            params: self.params.clone(),
        }))
    }

    fn dtype_device(&self) -> (DType, Device) {
        self.gate.dtype_and_device()
    }
}

pub struct AvgPool2d {
    kernel_size: usize,
    stride: usize,
}

impl AvgPool2d {
    pub fn new(kernel_size: usize, stride: usize) -> Self {
        Self {
            kernel_size,
            stride,
        }
    }

    pub fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        xs.avg_pool2d_with_stride(self.kernel_size, self.stride)
    }
}

/// Applies 2D reflection padding to a tensor of shape (N, C, H, W).
///
/// The `padding` argument is a 4-tuple (pad_left, pad_right, pad_top, pad_bottom).
/// For left padding, it reflects the values from column 1 up to pad_left (in reverse order);
/// for right padding, it reflects from the second-to-last column backwards, and similarly for
/// vertical (height) padding.
pub struct ReflectionPad2d {
    padding: (usize, usize, usize, usize),
}

impl ReflectionPad2d {
    pub fn new(padding: (usize, usize, usize, usize)) -> Self {
        Self { padding }
    }
}

impl Module for ReflectionPad2d {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let (pad_left, pad_right, pad_top, pad_bottom) = self.padding;

        let (_n, _c, h, w) = xs.dims4()?;

        // --- Horizontal Padding (along width, axis = 3) ---
        // For left padding, we reflect columns 1..=pad_left (in reverse order).
        let left_pad = if pad_left > 0 {
            // Create indices: [pad_left, pad_left-1, ..., 1]
            let indices: Vec<i64> = (1..=pad_left as i64).rev().collect();
            Some(xs.index_select(&Tensor::new(indices, &Device::Cpu)?, 3)?)
        } else {
            None
        };

        // For right padding, we reflect from the right side (excluding the last column).
        let right_pad = if pad_right > 0 {
            // For pad_right == 2, generate indices: [w-2, w-3, ... , w-1-pad_right]
            let start = w as i64 - 2;
            let indices: Vec<i64> = (0..pad_right as i64).map(|i| start - i).collect();
            Some(xs.index_select(&Tensor::new(indices, &Device::Cpu)?, 3)?)
        } else {
            None
        };

        // Concatenate horizontally (along width, dim=3)
        let x_padded_width = match (left_pad, right_pad) {
            (Some(l), Some(r)) => Tensor::cat(&[l, xs.clone(), r], 3)?,
            (Some(l), None) => Tensor::cat(&[l, xs.clone()], 3)?,
            (None, Some(r)) => Tensor::cat(&[xs.clone(), r], 3)?,
            (None, None) => xs.clone(),
        };

        // --- Vertical Padding (along height, axis = 2) ---
        // For top padding, reflect rows 1..=pad_top (in reverse order)
        let top_pad = if pad_top > 0 {
            let indices: Vec<i64> = (1..=pad_top as i64).rev().collect();
            Some(x_padded_width.index_select(&Tensor::new(indices, &Device::Cpu)?, 2)?)
        } else {
            None
        };

        // For bottom padding, reflect from the bottom (excluding the last row)
        let bottom_pad = if pad_bottom > 0 {
            let start = h as i64 - 2;
            let indices: Vec<i64> = (0..pad_bottom as i64).map(|i| start - i).collect();
            Some(x_padded_width.index_select(&Tensor::new(indices, &Device::Cpu)?, 2)?)
        } else {
            None
        };

        // Concatenate vertically (along height, dim=2)
        let x_padded = match (top_pad, bottom_pad) {
            (Some(t), Some(b)) => Tensor::cat(&[t, x_padded_width, b], 2)?,
            (Some(t), None) => Tensor::cat(&[t, x_padded_width], 2)?,
            (None, Some(b)) => Tensor::cat(&[x_padded_width, b], 2)?,
            (None, None) => x_padded_width,
        };

        Ok(x_padded)
    }
}

pub struct ScaledEmbedding {
    scale: f64,
    pub embedding: Tensor,
}

impl ScaledEmbedding {
    pub fn new(scale: f64, embedding: Embedding) -> Self {
        Self {
            scale,
            embedding: embedding.embeddings().clone(),
        }
    }

    pub fn embeddings(&self) -> &Tensor {
        &self.embedding
    }
}

impl Module for ScaledEmbedding {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let embedding = Embedding::new(self.embedding.clone(), self.embedding.dim(D::Minus1)?);
        xs.apply(&embedding)? * self.scale
    }
}

#[cfg(test)]
mod interleaved_mrope_tests {
    use super::*;

    /// Every frequency must read the plane its section assigns it: T everywhere except
    /// 1, 4, 7, ... (H) and 2, 5, 8, ... (W), each bounded by its mrope section.
    #[test]
    fn frequencies_read_their_assigned_plane() -> Result<()> {
        let dev = Device::Cpu;
        let (head_dim, batch, seq) = (128usize, 2usize, 5usize);
        let base = 10_000f32;
        let mrope_section = vec![11usize, 11, 10];
        let rope = Qwen3VLRotaryEmbedding::new(base, head_dim, &dev, mrope_section.clone())?;

        let pos: Vec<i64> = (0..3 * batch * seq).map(|i| (i % 7) as i64).collect();
        let position_ids = Tensor::from_vec(pos.clone(), (3, batch, seq), &dev)?;
        let got: Vec<f32> = rope
            .compute_cos_sin(&position_ids, DType::F32)?
            .0
            .flatten_all()?
            .to_vec1()?;

        let half = head_dim / 2;
        let inv: Vec<f32> = (0..head_dim)
            .step_by(2)
            .map(|i| 1f32 / base.powf(i as f32 / head_dim as f32))
            .collect();
        let mut plane = vec![0usize; half];
        for (dim_idx, offset) in [(1usize, 1usize), (2usize, 2usize)] {
            for i in (offset..)
                .step_by(3)
                .take(mrope_section[dim_idx])
                .take_while(|&i| i < half)
            {
                plane[i] = dim_idx;
            }
        }

        for b in 0..batch {
            for s in 0..seq {
                for j in 0..half {
                    let p = pos[plane[j] * batch * seq + b * seq + s] as f32;
                    let want = (p * inv[j]).cos();
                    let g = got[(b * seq + s) * half + j];
                    assert!((g - want).abs() < 1e-5, "b{b} s{s} j{j}: {g} vs {want}");
                }
            }
        }
        Ok(())
    }

    /// Qwen3.8-Flash-Next's YaRN (factor 4 over 262,144, theta 1e7, 64 rotary dims) on M-RoPE,
    /// which counts rotations over its 4x table: the ramp runs over frequencies 16..24, and the
    /// frequencies match the f32 arithmetic of the formulas above, computed in numpy.
    /// Counting over the original 262,144, as HF's YaRN does, puts it at 14..22 and moves every
    /// frequency between.
    #[test]
    fn yarn_mrope_ramp_and_frequencies() -> Result<()> {
        let yarn = |length: usize| Yarn {
            factor: 4.0,
            length,
            beta_fast: 32.0,
            beta_slow: 1.0,
        };
        let (mrope, hf) = (yarn(4 * 262_144), yarn(262_144));
        assert_eq!(mrope.range(1e7, 64), (16.0, 24.0));
        assert_eq!(hf.range(1e7, 64), (14.0, 22.0));
        let near = |got: f32, want: f32, what: &str| {
            assert!(
                (got - want).abs() <= 4.0 * f32::EPSILON * want,
                "{what}: {got:e} vs {want:e}"
            )
        };
        // numpy float32 over the range, ramp and frequency formulas.
        let want = [
            (0, 1.0),
            (15, 5.232_990_952_208_638e-4),
            (16, 3.162_277_862_429_619e-4),
            (17, 1.731_801_312_416_792e-4),
            (20, 2.635_603_232_192_807e-5),
            (23, 3.198_841_568_519_128_5e-6),
            (24, 1.405_853_367_941_745e-6),
            (31, 4.137_042_708_407_534_5e-8),
        ];
        let (got, other) = (mrope.inv_freq(1e7, 64), hf.inv_freq(1e7, 64));
        assert_eq!(got.len(), 32);
        for (i, want) in want {
            near(got[i], want as f32, &format!("frequency {i}"));
        }
        near(other[20], 1.844_922_4e-5, "HF frequency 20");
        // Outside the ramp both keep the original, or the original over the factor.
        for i in (0..14).chain(24..32) {
            assert_eq!(got[i], other[i], "frequency {i}");
        }
        assert!((mrope.mscale() - (0.1 * 4f64.ln() + 1.0)).abs() < 1e-15);

        // The embedding multiplies cos and sin by the factor, in f32, before any cast.
        let dev = Device::Cpu;
        let rope = Qwen3VLRotaryEmbedding::new_yarn(1e7, 64, &dev, vec![11, 11, 10], Some(mrope))?;
        let pos = Tensor::from_vec(vec![1_000_003u32; 3], (3, 1, 1), &dev)?;
        let (cos, sin) = rope.compute_cos_sin(&pos, DType::F32)?;
        let (cos, sin) = (
            cos.flatten_all()?.to_vec1::<f32>()?,
            sin.flatten_all()?.to_vec1::<f32>()?,
        );
        let at = |i: usize| (1_000_003f32 * got[i], 1.138_629_4f32);
        for i in [0, 20, 31] {
            let (a, m) = at(i);
            near(cos[i].abs() + 1.0, (a.cos() * m).abs() + 1.0, "cos");
            near(sin[i].abs() + 1.0, (a.sin() * m).abs() + 1.0, "sin");
        }
        near(cos[20], 0.387_679_13, "numpy cos at frequency 20");
        Ok(())
    }
}
