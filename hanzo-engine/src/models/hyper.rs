#![allow(clippy::cast_precision_loss)]

//! Gated-residual hyper-connections, the residual of zen6 (Qwen3.8-Flash-Next).
//!
//! The residual is `n` parallel streams. Each block reads one gated mean of them and writes its
//! output back into every stream through that stream's own gate:
//!
//! ```text
//! xn_s = x_s / rms(x_s) · w_s                                  per stream, w = 1 + w_gemma
//! u    = (1/n) Σ_s σ(W_up silu(W_down vec(xn) / n))_s ⊙ xn_s   the block input
//! x_s ← x_s + 2σ((W_inj vec(xn))_s / n) · f(u)
//! ```
//!
//! The mixer before the LM head is the same `u` with no write-back. States are
//! `[batch, seq, n, hidden]`, stream outer, so flattened they are the weights' `[..., n·hidden]`.
//!
//! The norm, `silu(r / n)`, the gated mean and the write-back each run in f32 and round once to
//! the activation dtype. The projections are bf16 GEMMs and return the activation dtype.
//!
//! GGUF, per `prefix` `blk.{i}.hc_attn`, `blk.{i}.hc_ffn` or the head's `output_hc`, as loaded
//! (`[out, in]`; the header lists them reversed): `{prefix}_norm.weight` `[n·h]` F32 with the
//! Gemma `+1` folded in, `{prefix}_down.weight` `[rank, n·h]`, `{prefix}_up.weight` `[n·h, rank]`
//! and, on the blocks only, `{prefix}_inject.weight` `[n, n·h]` F32.

use std::io::{Read, Seek};
use std::sync::Arc;

use hanzo_ml::{DType, Device, Result, Tensor};
use hanzo_quant::QuantMethod;

use crate::gguf::Content;
use crate::models::gdn::sigmoid;
use crate::models::quantized_qwen3_5_moe::gguf_qmm;

/// `xn_s = x_s / rms(x_s) · w_s` for each stream of `[b, s, n, h]`.
pub(crate) struct Norm {
    /// `[n, hidden]` f32.
    weight: Tensor,
    /// Ones, `[hidden]`: the fused RMS norm's weight, as `weight` differs per stream.
    unit: Tensor,
    eps: f32,
}

impl Norm {
    /// The weight `name` (`[n·h]` F32) over `n` streams.
    pub(crate) fn from_gguf<R: Read + Seek>(
        ct: &mut Content<'_, R>,
        name: &str,
        n: usize,
        eps: f32,
        dev: &Device,
    ) -> Result<Self> {
        let weight = ct.tensor(name, dev)?.dequantize(dev)?.reshape((n, ()))?;
        Ok(Self {
            unit: Tensor::ones(weight.dim(1)?, DType::F32, dev)?,
            weight,
            eps,
        })
    }

    /// A norm over the per-stream weight `[n, hidden]` f32.
    pub(crate) fn new(weight: Tensor, eps: f32) -> Result<Self> {
        Ok(Self {
            unit: Tensor::ones(weight.dim(1)?, DType::F32, weight.device())?,
            weight,
            eps,
        })
    }

    /// The per-stream weight, `[n, hidden]` f32.
    #[cfg(test)]
    pub(crate) fn weight(&self) -> &Tensor {
        &self.weight
    }

    /// `n · hidden`, the width of the streams it norms.
    pub(crate) fn width(&self) -> usize {
        self.weight.elem_count()
    }

    pub(crate) fn forward(&self, x: &Tensor) -> Result<Tensor> {
        if !x.track_op() {
            if let Some(out) = hanzo_ml::zen6::try_hyper_rms_norm(x, &self.weight, self.eps)? {
                return Ok(out);
            }
        }
        let x32 = x.to_dtype(DType::F32)?.contiguous()?;
        hanzo_nn::ops::rms_norm(&x32, &self.unit, self.eps)?
            .broadcast_mul(&self.weight)?
            .to_dtype(x.dtype())
    }
}

/// Deferred residual write-back (`x + gate * y`), fused into the next Hyper-Connection's
/// `hc_ndn_afq` launch on Metal decode so 79 of 80 `hc_combine` launches disappear.
pub(crate) struct PendingWrite {
    pub(crate) y: Tensor,
    pub(crate) gate: Tensor,
}

/// Materialize an optional deferred residual write-back into `x`.
pub(crate) fn flush_pending(x: Tensor, pending: Option<PendingWrite>) -> Result<Tensor> {
    let Some(p) = pending else {
        return Ok(x);
    };
    if let Some(out) = hanzo_ml::zen6::try_hyper_combine_gated(&x, &p.y, &p.gate)? {
        return Ok(out);
    }
    let y = p
        .y
        .to_dtype(DType::F32)?
        .unsqueeze(2)?
        .broadcast_mul(&p.gate.to_dtype(DType::F32)?.unsqueeze(3)?)?;
    x.to_dtype(DType::F32)?
        .broadcast_add(&y)?
        .to_dtype(x.dtype())
}

/// Reads the streams into one block input.
pub(crate) struct Mixer {
    pub(crate) norm: Norm,
    down: Arc<dyn QuantMethod>,
    up: Arc<dyn QuantMethod>,
    rank: usize,
}

impl Mixer {
    /// The mixer at `prefix` over `n` streams.
    pub(crate) fn from_gguf<R: Read + Seek>(
        ct: &mut Content<'_, R>,
        prefix: &str,
        n: usize,
        eps: f32,
        dev: &Device,
    ) -> Result<Self> {
        let training = hanzo_quant::projection::training();
        let wrap = |suffix: &str, q: hanzo_ml::quantized::QTensor| -> Result<Arc<dyn QuantMethod>> {
            let (out_dim, in_dim) = q.shape().dims2()?;
            let qmm = gguf_qmm(q)?;
            if training {
                Ok(hanzo_quant::projection::wrap(
                    &format!("{prefix}.{suffix}"),
                    in_dim,
                    out_dim,
                    qmm,
                ))
            } else {
                Ok(qmm)
            }
        };
        let down_q = ct.tensor(&format!("{prefix}_down.weight"), dev)?;
        let (rank, _) = down_q.shape().dims2()?;
        Ok(Self {
            norm: Norm::from_gguf(ct, &format!("{prefix}_norm.weight"), n, eps, dev)?,
            down: wrap("down", down_q)?,
            up: wrap("up", ct.tensor(&format!("{prefix}_up.weight"), dev)?)?,
            rank,
        })
    }

    /// The mixer at `vb` (a `GatedResidual` of the safetensors checkpoint) over `n` streams:
    /// `hc_norm.weight` `[n·h]` BF16 holds the Gemma weight, so the norm multiplies by `1 + w`
    /// (the `+1` GGUF folds in at conversion); `input_mix_weight_down` `[rank, n·h]` and
    /// `input_mix_weight_up` `[n·h, rank]` are bf16 GEMMs.
    pub(crate) fn new(vb: &hanzo_quant::ShardedVarBuilder, n: usize, eps: f32) -> Result<Self> {
        Self::new_with_quant(vb, n, eps, &None, false)
    }

    pub(crate) fn new_with_quant(
        vb: &hanzo_quant::ShardedVarBuilder,
        n: usize,
        eps: f32,
        quant: &Option<hanzo_quant::QuantizedConfig>,
        folded: bool,
    ) -> Result<Self> {
        let host = vb.clone().set_device(Device::Cpu);
        let w = host.get_unchecked_dtype("hc_norm.weight", DType::F32)?;
        let hn = w.dim(0)?;
        let down_dtype = if host.contains_tensor("input_mix_weight_down.scales") {
            DType::U32
        } else {
            DType::BF16
        };
        let rank = host
            .get_unchecked_dtype("input_mix_weight_down.weight", down_dtype)?
            .dim(0)?;
        let dev = vb.device().clone();
        let w_dev = w.to_device(&dev)?;
        let weight = if folded { w_dev } else { (w_dev + 1.0)? }.reshape((n, hn / n))?;
        Ok(Self {
            norm: Norm::new(weight, eps)?,
            down: hanzo_quant::linear_no_bias(hn, rank, quant, vb.pp("input_mix_weight_down"))?,
            up: hanzo_quant::linear_no_bias(rank, hn, quant, vb.pp("input_mix_weight_up"))?,
            rank,
        })
    }

    /// The streams of `[b, s, n, h]`, each normed by its own weight.
    pub(crate) fn norm(&self, x: &Tensor) -> Result<Tensor> {
        self.norm.forward(x)
    }

    /// The block input `[b, s, h]` from the normed streams and down-projected `r` `[b, s, rank]`.
    pub(crate) fn mix_from_r(&self, xn: &Tensor, r: &Tensor) -> Result<Tensor> {
        let (b, s, n, h) = xn.dims4()?;
        let g = self.up.forward(&silu(r, n)?)?;
        mean(xn, &g.reshape((b, s, n, h))?)
    }

    /// The block input `[b, s, h]` and materialized streams `[b, s, n, h]` from `(x, pending)`.
    pub(crate) fn mix_from_x_deferred(
        &self,
        x: Tensor,
        pending: Option<PendingWrite>,
    ) -> Result<(Tensor, Tensor)> {
        #[cfg(feature = "metal")]
        if x.device().is_metal() && matches!(x.dtype(), DType::F32 | DType::F16 | DType::BF16) {
            if let (Some(down), Some(up)) = (self.down.afq_inner(), self.up.afq_inner()) {
                let pend_ref = pending.as_ref().map(|p| (&p.y, &p.gate));
                if let Some((u, _, updated_x)) = hanzo_quant::metal_hc_fused_decode_afq(
                    &x,
                    &self.norm.weight,
                    self.norm.eps,
                    &down,
                    &up,
                    false,
                    pend_ref,
                )? {
                    return Ok((u, updated_x.unwrap_or(x)));
                }
            }
        }
        #[cfg(feature = "cuda")]
        if x.device().is_cuda()
            && !x.track_op()
            && pending
                .as_ref()
                .is_none_or(|p| !p.y.track_op() && !p.gate.track_op())
            && matches!(x.dtype(), DType::F32 | DType::F16 | DType::BF16)
        {
            if let (Some((down_w, None)), Some((up_w, None))) =
                (self.down.unquant_weight_bias(), self.up.unquant_weight_bias())
            {
                let pend_ref = pending.as_ref().map(|p| (&p.y, &p.gate));
                if let Some((u, _, updated_x)) = hanzo_quant::cuda_hc_fused_decode_unquant(
                    &x,
                    &self.norm.weight,
                    self.norm.eps,
                    &down_w,
                    &up_w,
                    false,
                    pend_ref,
                )? {
                    return Ok((u, updated_x.unwrap_or(x)));
                }
            }
        }
        let x = flush_pending(x, pending)?;
        let xn = self.norm(&x)?;
        Ok((self.mix(&xn)?, x))
    }

    /// The block input `[b, s, h]` from the normed streams.
    pub(crate) fn mix(&self, xn: &Tensor) -> Result<Tensor> {
        let (b, s, n, h) = xn.dims4()?;
        let r = self.down.forward(&xn.reshape((b, s, n * h))?)?;
        let r = if r.dim(hanzo_ml::D::Minus1)? > self.rank {
            r.narrow(hanzo_ml::D::Minus1, 0, self.rank)?.contiguous()?
        } else {
            r
        };
        self.mix_from_r(xn, &r)
    }

    /// Differentiable [`Self::mix`] that propagates gradients through quantized GGUF/NVFP4/FP8
    /// `down` and `up` projections even when the model was loaded without `Training::load`.
    pub(crate) fn mix_differentiable(&self, xn: &Tensor) -> Result<Tensor> {
        let (b, s, n, h) = xn.dims4()?;
        let flat = xn.reshape((b, s, n * h))?;
        let down_q = crate::models::zen7_lora::LoraQuant::frozen(self.down.clone());
        let up_q = crate::models::zen7_lora::LoraQuant::frozen(self.up.clone());
        let r = down_q.forward(&flat)?;
        let r = if r.dim(hanzo_ml::D::Minus1)? > self.rank {
            r.narrow(hanzo_ml::D::Minus1, 0, self.rank)?.contiguous()?
        } else {
            r
        };
        let g = up_q.forward(&silu(&r, n)?)?;
        mean(xn, &g.reshape((b, s, n, h))?)
    }
}

/// A block inside a hyper-connection: its input comes from the [`Mixer`] and its output goes
/// back into every stream.
pub(crate) struct Branch {
    pub(crate) mixer: Mixer,
    /// Separate `{prefix}_inject.weight` when present; `None` when `mixer.down` holds the
    /// merged `{prefix}_down_inject.weight` (`[rank + n, n·h]`).
    inject: Option<Arc<dyn QuantMethod>>,
}

impl Branch {
    /// The branch at `vb` over `n` streams: the [`Mixer`] and `block_inject_weight` `[n, n·h]`, a
    /// bf16 GEMM of its own (merged into the down projection, each output row is the same).
    pub(crate) fn new(vb: &hanzo_quant::ShardedVarBuilder, n: usize, eps: f32) -> Result<Self> {
        Self::new_with_quant(vb, n, eps, &None, false)
    }

    pub(crate) fn new_with_quant(
        vb: &hanzo_quant::ShardedVarBuilder,
        n: usize,
        eps: f32,
        quant: &Option<hanzo_quant::QuantizedConfig>,
        folded: bool,
    ) -> Result<Self> {
        if vb.contains_tensor("block_inject_weight.weight") {
            let mut mixer = Mixer::new_with_quant(vb, n, eps, quant, folded)?;
            let hn = mixer.norm.width();
            let inject =
                hanzo_quant::linear_no_bias(hn, n, quant, vb.pp("block_inject_weight"))?;
            // Fuse unquantized `input_mix_weight_down` [rank, n*h] + `block_inject_weight` [n, n*h]
            // into one [rank + n, n*h] matrix so inference takes the fused
            // `try_hyper_split_silu_inj` + `try_hyper_combine_gated` CUDA/Metal path (eliminating
            // 80 tiny [4, 8192] GEMMs + 240+ unfused ops per decode step).
            if !hanzo_quant::projection::training() {
                if let (Some((down_w, None)), Some((inj_w, None))) =
                    (mixer.down.unquant_weight_bias(), inject.unquant_weight_bias())
                {
                    if down_w.dtype() == inj_w.dtype() && down_w.device().same_device(inj_w.device())
                    {
                        let merged = Tensor::cat(&[&down_w, &inj_w], 0)?.contiguous()?;
                        mixer.down = Arc::new(hanzo_quant::UnquantLinear::new(
                            hanzo_quant::QuantMethodConfig::Unquantized(hanzo_nn::Linear::new(
                                merged, None,
                            )),
                        )?);
                        return Ok(Self {
                            mixer,
                            inject: None,
                        });
                    }
                }
            }
            return Ok(Self {
                mixer,
                inject: Some(inject),
            });
        }
        // Pre-merged MLX checkpoint: `input_mix_weight_down` holds `[rank + n, n * h]`
        // and `input_mix_weight_up` holds `[n * h, rank]`.
        let host = vb.clone().set_device(Device::Cpu);
        let w = host.get_unchecked_dtype("hc_norm.weight", DType::F32)?;
        let hn = w.dim(0)?;
        let down_dtype = if host.contains_tensor("input_mix_weight_down.scales") {
            DType::U32
        } else {
            DType::BF16
        };
        let down_rows = host
            .get_unchecked_dtype("input_mix_weight_down.weight", down_dtype)?
            .dim(0)?;
        let rank = down_rows.checked_sub(n).ok_or_else(|| {
            hanzo_ml::Error::Msg(format!(
                "merged input_mix_weight_down width {down_rows} smaller than stream count {n}"
            ))
        })?;
        let dev = vb.device().clone();
        let w_dev = w.to_device(&dev)?;
        let weight = if folded { w_dev } else { (w_dev + 1.0)? }.reshape((n, hn / n))?;
        let mixer = Mixer {
            norm: Norm::new(weight, eps)?,
            down: hanzo_quant::linear_no_bias(
                hn,
                down_rows,
                quant,
                vb.pp("input_mix_weight_down"),
            )?,
            up: hanzo_quant::linear_no_bias(rank, hn, quant, vb.pp("input_mix_weight_up"))?,
            rank,
        };
        Ok(Self {
            mixer,
            inject: None,
        })
    }

    /// The block input `[b, s, h]` and the injection logits `[b, s, n]` from the streams.
    fn mix_and_inject(&self, xn: &Tensor) -> Result<(Tensor, Tensor)> {
        let (b, s, n, h) = xn.dims4()?;
        let flat = xn.reshape((b, s, n * h))?;
        if let Some(ref inject) = self.inject {
            let inj = inject.forward(&flat)?;
            Ok((self.mixer.mix(xn)?, inj))
        } else {
            let di = self.mixer.down.forward(&flat)?;
            let total = di.dim(2)?;
            let rank = total.checked_sub(n).ok_or_else(|| {
                hanzo_ml::Error::Msg(format!(
                    "merged down_inject width {total} smaller than stream count {n}"
                ))
            })?;
            let r = di.narrow(2, 0, rank)?.contiguous()?;
            let inj = di.narrow(2, rank, n)?.contiguous()?;
            Ok((self.mixer.mix_from_r(xn, &r)?, inj))
        }
    }

    /// The block input `[b, s, h]` and the injection logits `[b, s, n]` from the streams.
    pub(crate) fn mix(&self, x: &Tensor) -> Result<(Tensor, Tensor)> {
        let xn = self.mixer.norm(x)?;
        self.mix_and_inject(&xn)
    }

    /// The branch at `prefix` over `n` streams. Accepts either the merged
    /// `{prefix}_down_inject.weight` (`[rank + n, n·h]`) or separate `{prefix}_down.weight` and
    /// `{prefix}_inject.weight`.
    pub(crate) fn from_gguf<R: Read + Seek>(
        ct: &mut Content<'_, R>,
        prefix: &str,
        n: usize,
        eps: f32,
        dev: &Device,
    ) -> Result<Self> {
        let training = hanzo_quant::projection::training();
        let wrap = |suffix: &str, q: hanzo_ml::quantized::QTensor| -> Result<Arc<dyn QuantMethod>> {
            let (out_dim, in_dim) = q.shape().dims2()?;
            let qmm = gguf_qmm(q)?;
            if training {
                Ok(hanzo_quant::projection::wrap(
                    &format!("{prefix}.{suffix}"),
                    in_dim,
                    out_dim,
                    qmm,
                ))
            } else {
                Ok(qmm)
            }
        };
        let merged = format!("{prefix}_down_inject.weight");
        if ct.has_tensor(&merged) {
            let up_q = ct.tensor(&format!("{prefix}_up.weight"), dev)?;
            let (_, rank) = up_q.shape().dims2()?;
            let mixer = Mixer {
                norm: Norm::from_gguf(ct, &format!("{prefix}_norm.weight"), n, eps, dev)?,
                down: wrap("down_inject", ct.tensor(&merged, dev)?)?,
                up: wrap("up", up_q)?,
                rank,
            };
            Ok(Self {
                mixer,
                inject: None,
            })
        } else {
            Ok(Self {
                mixer: Mixer::from_gguf(ct, prefix, n, eps, dev)?,
                inject: Some(wrap(
                    "inject",
                    ct.tensor(&format!("{prefix}_inject.weight"), dev)?,
                )?),
            })
        }
    }

    /// The block input `[b, s, h]` alone, for a caller that writes nothing back.
    pub(crate) fn input(&self, x: &Tensor) -> Result<Tensor> {
        #[cfg(feature = "metal")]
        if x.device().is_metal()
            && self.inject.is_none()
            && matches!(x.dtype(), DType::F32 | DType::F16 | DType::BF16)
        {
            if let (Some(down), Some(up)) =
                (self.mixer.down.afq_inner(), self.mixer.up.afq_inner())
            {
                if let Some((u, _, _)) = hanzo_quant::metal_hc_fused_decode_afq(
                    x,
                    &self.mixer.norm.weight,
                    self.mixer.norm.eps,
                    &down,
                    &up,
                    true,
                    None,
                )? {
                    return Ok(u);
                }
            }
        }
        #[cfg(feature = "cuda")]
        if x.device().is_cuda()
            && !x.track_op()
            && self.inject.is_none()
            && matches!(x.dtype(), DType::F32 | DType::F16 | DType::BF16)
        {
            if let (Some((down_w, None)), Some((up_w, None))) = (
                self.mixer.down.unquant_weight_bias(),
                self.mixer.up.unquant_weight_bias(),
            ) {
                if let Some((u, _, _)) = hanzo_quant::cuda_hc_fused_decode_unquant(
                    x,
                    &self.mixer.norm.weight,
                    self.mixer.norm.eps,
                    &down_w,
                    &up_w,
                    true,
                    None,
                )? {
                    return Ok(u);
                }
            }
        }
        let xn = self.mixer.norm(x)?;
        if self.inject.is_some() {
            self.mixer.mix(&xn)
        } else {
            Ok(self.mix_and_inject(&xn)?.0)
        }
    }

    /// Like [`Branch::apply`], but folds an incoming [`PendingWrite`] into this branch's
    /// fused norm+down kernel and returns this branch's own write-back as a [`PendingWrite`]
    /// on Metal/CUDA decode — eliminating `hc_combine` launches between consecutive branches.
    pub(crate) fn apply_deferred(
        &self,
        x: Tensor,
        pending: Option<PendingWrite>,
        f: impl FnOnce(&Tensor) -> Result<Tensor>,
    ) -> Result<(Tensor, Option<PendingWrite>)> {
        #[cfg(feature = "metal")]
        if x.device().is_metal()
            && self.inject.is_none()
            && matches!(x.dtype(), DType::F32 | DType::F16 | DType::BF16)
        {
            if let (Some(down), Some(up)) =
                (self.mixer.down.afq_inner(), self.mixer.up.afq_inner())
            {
                let pend_ref = pending.as_ref().map(|p| (&p.y, &p.gate));
                if let Some((u, Some(inj_gate), updated_x)) =
                    hanzo_quant::metal_hc_fused_decode_afq(
                        &x,
                        &self.mixer.norm.weight,
                        self.mixer.norm.eps,
                        &down,
                        &up,
                        true,
                        pend_ref,
                    )?
                {
                    let x_cur = updated_x.unwrap_or(x);
                    let y = f(&u)?;
                    return Ok((
                        x_cur,
                        Some(PendingWrite {
                            y,
                            gate: inj_gate,
                        }),
                    ));
                }
            }
        }
        #[cfg(feature = "cuda")]
        if x.device().is_cuda()
            && !x.track_op()
            && pending
                .as_ref()
                .is_none_or(|p| !p.y.track_op() && !p.gate.track_op())
            && self.inject.is_none()
            && matches!(x.dtype(), DType::F32 | DType::F16 | DType::BF16)
        {
            if let (Some((down_w, None)), Some((up_w, None))) = (
                self.mixer.down.unquant_weight_bias(),
                self.mixer.up.unquant_weight_bias(),
            ) {
                let pend_ref = pending.as_ref().map(|p| (&p.y, &p.gate));
                if let Some((u, Some(inj_gate), updated_x)) =
                    hanzo_quant::cuda_hc_fused_decode_unquant(
                        &x,
                        &self.mixer.norm.weight,
                        self.mixer.norm.eps,
                        &down_w,
                        &up_w,
                        true,
                        pend_ref,
                    )?
                {
                    let x_cur = updated_x.unwrap_or(x);
                    let y = f(&u)?;
                    return Ok((
                        x_cur,
                        Some(PendingWrite {
                            y,
                            gate: inj_gate,
                        }),
                    ));
                }
            }
        }
        let x = flush_pending(x, pending)?;
        Ok((self.apply(&x, f)?, None))
    }

    /// `x_s + 2σ((W_inj vec(xn))_s / n) · f(u)` over `[b, s, n, h]`, where `f` maps the block
    /// input `[b, s, h]` to the block output.
    pub(crate) fn apply(
        &self,
        x: &Tensor,
        f: impl FnOnce(&Tensor) -> Result<Tensor>,
    ) -> Result<Tensor> {
        #[cfg(feature = "metal")]
        if x.device().is_metal()
            && self.inject.is_none()
            && matches!(x.dtype(), DType::F32 | DType::F16 | DType::BF16)
        {
            if let (Some(down), Some(up)) =
                (self.mixer.down.afq_inner(), self.mixer.up.afq_inner())
            {
                if let Some((u, Some(inj_gate), _)) = hanzo_quant::metal_hc_fused_decode_afq(
                    x,
                    &self.mixer.norm.weight,
                    self.mixer.norm.eps,
                    &down,
                    &up,
                    true,
                    None,
                )? {
                    let y = f(&u)?;
                    return flush_pending(
                        x.clone(),
                        Some(PendingWrite {
                            y,
                            gate: inj_gate,
                        }),
                    );
                }
            }
        }
        #[cfg(feature = "cuda")]
        if x.device().is_cuda()
            && !x.track_op()
            && self.inject.is_none()
            && matches!(x.dtype(), DType::F32 | DType::F16 | DType::BF16)
        {
            if let (Some((down_w, None)), Some((up_w, None))) = (
                self.mixer.down.unquant_weight_bias(),
                self.mixer.up.unquant_weight_bias(),
            ) {
                if let Some((u, Some(inj_gate), _)) = hanzo_quant::cuda_hc_fused_decode_unquant(
                    x,
                    &self.mixer.norm.weight,
                    self.mixer.norm.eps,
                    &down_w,
                    &up_w,
                    true,
                    None,
                )? {
                    let y = f(&u)?;
                    return flush_pending(
                        x.clone(),
                        Some(PendingWrite {
                            y,
                            gate: inj_gate,
                        }),
                    );
                }
            }
        }
        if self.inject.is_none() && matches!(x.dtype(), DType::F32 | DType::F16 | DType::BF16) {
            let xn = self.mixer.norm(x)?;
            let (b, s, n, h) = xn.dims4()?;
            let flat = xn.reshape((b, s, n * h))?;
            let di = self.mixer.down.forward(&flat)?;
            let total = di.dim(2)?;
            let rank = total.checked_sub(n).ok_or_else(|| {
                hanzo_ml::Error::Msg(format!(
                    "merged down_inject width {total} smaller than stream count {n}"
                ))
            })?;
            if !di.track_op() {
                if let Some((r_act, inj_gate)) =
                    hanzo_ml::zen6::try_hyper_split_silu_inj(&di, rank, n)?
                {
                    let g = self.mixer.up.forward(&r_act)?.reshape((b, s, n, h))?;
                    let u = mean(&xn, &g)?;
                    let y = f(&u)?;
                    if !x.track_op() && !y.track_op() && !inj_gate.track_op() {
                        if let Some(out) =
                            hanzo_ml::zen6::try_hyper_combine_gated(x, &y, &inj_gate)?
                        {
                            return Ok(out);
                        }
                    }
                    let y_e = y
                        .to_dtype(DType::F32)?
                        .unsqueeze(2)?
                        .broadcast_mul(&inj_gate.to_dtype(DType::F32)?.unsqueeze(3)?)?;
                    return x
                        .to_dtype(DType::F32)?
                        .broadcast_add(&y_e)?
                        .to_dtype(x.dtype());
                }
            }
            let r = di.narrow(2, 0, rank)?;
            let inj = di.narrow(2, rank, n)?;
            let g = self
                .mixer
                .up
                .forward(&silu(&r, n)?)?
                .reshape((b, s, n, h))?;
            let u = mean(&xn, &g)?;
            let y = f(&u)?;
            return combine(x, &y, &inj);
        }
        let xn = self.mixer.norm(x)?;
        let (u, inj) = self.mix_and_inject(&xn)?;
        let y = f(&u)?;
        combine(x, &y, &inj)
    }
}

/// The streams at the embedding: `n` copies of `e`, `[b, s, h] -> [b, s, n, h]`.
pub(crate) fn expand(e: &Tensor, n: usize) -> Result<Tensor> {
    let (b, s, h) = e.dims3()?;
    e.unsqueeze(2)?.broadcast_as((b, s, n, h))?.contiguous()
}

/// `silu(r / n)` in f32, rounded once.
fn silu(r: &Tensor, n: usize) -> Result<Tensor> {
    if !r.track_op() {
        if let Some(out) = hanzo_ml::zen6::try_hyper_silu_div(r, n)? {
            return Ok(out);
        }
    }
    (r.to_dtype(DType::F32)? / n as f64)?
        .silu()?
        .to_dtype(r.dtype())
}

/// `(1/n) Σ_s σ(g_s) ⊙ xn_s` over `[b, s, n, h]`, accumulated in f32 and rounded once.
fn mean(xn: &Tensor, g: &Tensor) -> Result<Tensor> {
    if !xn.track_op() && !g.track_op() {
        if let Some(out) = hanzo_ml::zen6::try_hyper_mean(xn, g)? {
            return Ok(out);
        }
    }
    let n = xn.dim(2)?;
    let gated = (sigmoid(&g.to_dtype(DType::F32)?)? * xn.to_dtype(DType::F32)?)?;
    (gated.sum(2)? / n as f64)?.to_dtype(xn.dtype())
}

/// `x_s + 2σ(inj_s / n) · y` for `x` `[b, s, n, h]`, `y` `[b, s, h]` and `inj` `[b, s, n]`, in
/// f32 and rounded once.
pub(crate) fn combine(x: &Tensor, y: &Tensor, inj: &Tensor) -> Result<Tensor> {
    if !x.track_op() && !y.track_op() && !inj.track_op() {
        if let Some(out) = hanzo_ml::zen6::try_hyper_combine(x, y, inj)? {
            return Ok(out);
        }
    }
    let n = x.dim(2)?;
    let gate = (sigmoid(&(inj.to_dtype(DType::F32)? / n as f64)?)? * 2.0)?;
    let y = y
        .to_dtype(DType::F32)?
        .unsqueeze(2)?
        .broadcast_mul(&gate.unsqueeze(3)?)?;
    x.to_dtype(DType::F32)?
        .broadcast_add(&y)?
        .to_dtype(x.dtype())
}

/// The gated residual in f64 over one token's `[n·h]` row, stream outer.
#[cfg(test)]
pub(crate) mod reference {
    pub(crate) fn sigmoid(x: f64) -> f64 {
        1.0 / (1.0 + (-x).exp())
    }

    /// `F.linear(x, w)` for a row-major `[out, in]` weight.
    pub(crate) fn linear(w: &[f64], x: &[f64]) -> Vec<f64> {
        w.chunks(x.len())
            .map(|row| row.iter().zip(x).map(|(a, b)| a * b).sum())
            .collect()
    }

    /// The grouped Gemma RMSNorm, one group per stream. The GGUF folds `1 + w` into `w`, so `w`
    /// multiplies directly.
    pub(crate) fn norm(x: &[f64], w: &[f64], h: usize, eps: f64) -> Vec<f64> {
        let mut out = Vec::with_capacity(x.len());
        for (xs, ws) in x.chunks(h).zip(w.chunks(h)) {
            let rrms = 1.0 / (xs.iter().map(|v| v * v).sum::<f64>() / h as f64 + eps).sqrt();
            out.extend(xs.iter().zip(ws).map(|(v, w)| v * rrms * w));
        }
        out
    }

    /// `silu(r / n)`.
    pub(crate) fn silu(r: f64, n: usize) -> f64 {
        let x = r / n as f64;
        x * sigmoid(x)
    }

    /// `(1/n) Σ_s σ(g_s) xn_s`.
    pub(crate) fn mean(xn: &[f64], g: &[f64], h: usize) -> Vec<f64> {
        let n = xn.len() / h;
        (0..h)
            .map(|i| {
                (0..n)
                    .map(|s| sigmoid(g[s * h + i]) * xn[s * h + i])
                    .sum::<f64>()
                    / n as f64
            })
            .collect()
    }

    /// The block input from the normed streams.
    pub(crate) fn mix(xn: &[f64], down: &[f64], up: &[f64], h: usize) -> Vec<f64> {
        let n = xn.len() / h;
        let lora: Vec<f64> = linear(down, xn).into_iter().map(|r| silu(r, n)).collect();
        mean(xn, &linear(up, &lora), h)
    }

    /// `x_s + 2σ(inj_s / n) · y`.
    pub(crate) fn combine(x: &[f64], y: &[f64], inj: &[f64]) -> Vec<f64> {
        let n = inj.len();
        let mut out = Vec::with_capacity(x.len());
        for (xs, i) in x.chunks(y.len()).zip(inj) {
            let gate = 2.0 * sigmoid(i / n as f64);
            out.extend(xs.iter().zip(y).map(|(x, y)| x + gate * y));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hanzo_ml::quantized::{gguf_file, GgmlDType, QTensor};
    use rand::{rngs::StdRng, Rng, SeedableRng};

    const N: usize = 4;
    const H: usize = 64;
    const RANK: usize = 8;
    const EPS: f32 = 1e-6;
    const BATCH: usize = 2;
    const SEQ: usize = 3;

    /// One hyper-connection's weights, row-major `[out, in]`.
    struct Weights {
        norm: Vec<f32>,
        down: Vec<f32>,
        up: Vec<f32>,
        inject: Vec<f32>,
    }

    fn uniform(rng: &mut StdRng, len: usize, lo: f32, hi: f32) -> Vec<f32> {
        (0..len).map(|_| rng.random_range(lo..hi)).collect()
    }

    /// Scales that keep the gates away from saturation, so every term reaches the output.
    fn weights(rng: &mut StdRng) -> Weights {
        Weights {
            norm: uniform(rng, N * H, 0.6, 1.2),
            down: uniform(rng, RANK * N * H, -0.15, 0.15),
            up: uniform(rng, N * H * RANK, -1.5, 1.5),
            inject: uniform(rng, N * N * H, -0.2, 0.2),
        }
    }

    fn tensor(data: &[f32], dims: &[usize]) -> Result<Tensor> {
        Tensor::from_vec(data.to_vec(), dims, &Device::Cpu)
    }

    fn f64s(t: &Tensor) -> Result<Vec<f64>> {
        Ok(t.to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?
            .into_iter()
            .map(f64::from)
            .collect())
    }

    fn widen(v: &[f32]) -> Vec<f64> {
        v.iter().copied().map(f64::from).collect()
    }

    /// A block branch at `blk.0.hc_attn` and the head mixer at `output_hc`, read back from an
    /// unquantized GGUF with the real file's names and dims.
    fn load(block: &Weights, head: &Weights) -> Result<(Branch, Mixer)> {
        let dev = Device::Cpu;
        let mut owned = Vec::new();
        for (prefix, w) in [("blk.0.hc_attn", block), ("output_hc", head)] {
            let mut put = |name: &str, data: &[f32], dims: &[usize]| -> Result<()> {
                owned.push((
                    format!("{prefix}_{name}.weight"),
                    QTensor::quantize(&tensor(data, dims)?, GgmlDType::F32)?,
                ));
                Ok(())
            };
            put("norm", &w.norm, &[N * H])?;
            put("down", &w.down, &[RANK, N * H])?;
            put("up", &w.up, &[N * H, RANK])?;
            if prefix != "output_hc" {
                put("inject", &w.inject, &[N, N * H])?;
            }
        }
        let tensors: Vec<(&str, &QTensor)> = owned.iter().map(|(n, t)| (n.as_str(), t)).collect();
        let dir = tempfile::tempdir().map_err(hanzo_ml::Error::msg)?;
        let path = dir.path().join("hyper.gguf");
        // Content wants an architecture it knows; the loaders read only the tensors above.
        let arch = gguf_file::Value::String("qwen35moe".to_string());
        let mut file = std::fs::File::create(&path).map_err(hanzo_ml::Error::msg)?;
        gguf_file::write(&mut file, &[("general.architecture", &arch)], &tensors)?;

        let mut files = [std::fs::File::open(&path).map_err(hanzo_ml::Error::msg)?];
        let mut readers: Vec<&mut std::fs::File> = files.iter_mut().collect();
        let mut ct = Content::from_readers(&mut readers)?;
        Ok((
            Branch::from_gguf(&mut ct, "blk.0.hc_attn", N, EPS, &dev)?,
            Mixer::from_gguf(&mut ct, "output_hc", N, EPS, &dev)?,
        ))
    }

    /// Largest deviation from the reference over its largest magnitude.
    fn relative(got: &[f64], want: &[f64]) -> f64 {
        assert_eq!(got.len(), want.len());
        let scale = want.iter().fold(0f64, |m, v| m.max(v.abs()));
        let worst = got
            .iter()
            .zip(want)
            .fold(0f64, |m, (g, w)| m.max((g - w).abs()));
        worst / scale
    }

    fn check_mix(mixer: &Mixer, w: &Weights, rng: &mut StdRng) -> Result<()> {
        let x = uniform(rng, BATCH * SEQ * N * H, -1.0, 1.0);
        let got = f64s(&mixer.mix(&mixer.norm(&tensor(&x, &[BATCH, SEQ, N, H])?)?)?)?;
        let (norm, down, up) = (widen(&w.norm), widen(&w.down), widen(&w.up));
        let want: Vec<f64> = widen(&x)
            .chunks(N * H)
            .flat_map(|row| {
                reference::mix(
                    &reference::norm(row, &norm, H, f64::from(EPS)),
                    &down,
                    &up,
                    H,
                )
            })
            .collect();
        let err = relative(&got, &want);
        assert!(err < 1e-5, "mix is {err:.2e} off the reference");
        Ok(())
    }

    #[test]
    fn mix_matches_reference() -> Result<()> {
        let mut rng = StdRng::seed_from_u64(0x6879);
        let (block, head) = (weights(&mut rng), weights(&mut rng));
        let (branch, _) = load(&block, &head)?;
        check_mix(&branch.mixer, &block, &mut rng)
    }

    /// The head mixer reads the same three tensors under `output_hc` and has no `_inject`.
    #[test]
    fn head_matches_reference() -> Result<()> {
        let mut rng = StdRng::seed_from_u64(0x6865);
        let (block, head) = (weights(&mut rng), weights(&mut rng));
        let (_, mixer) = load(&block, &head)?;
        check_mix(&mixer, &head, &mut rng)
    }

    /// A branch around a linear block equals the reference's mix, block and combine.
    #[test]
    fn apply_matches_reference() -> Result<()> {
        let mut rng = StdRng::seed_from_u64(0x6170);
        let (block, head) = (weights(&mut rng), weights(&mut rng));
        let (branch, _) = load(&block, &head)?;
        let f = uniform(&mut rng, H * H, -0.2, 0.2);
        let x = uniform(&mut rng, BATCH * SEQ * N * H, -1.0, 1.0);

        let ft = tensor(&f, &[H, H])?;
        let got = f64s(&branch.apply(&tensor(&x, &[BATCH, SEQ, N, H])?, |u| {
            u.broadcast_matmul(&ft.t()?)
        })?)?;

        let (norm, down, up, inject) = (
            widen(&block.norm),
            widen(&block.down),
            widen(&block.up),
            widen(&block.inject),
        );
        let f = widen(&f);
        let want: Vec<f64> = widen(&x)
            .chunks(N * H)
            .flat_map(|row| {
                let xn = reference::norm(row, &norm, H, f64::from(EPS));
                let y = reference::linear(&f, &reference::mix(&xn, &down, &up, H));
                reference::combine(row, &y, &reference::linear(&inject, &xn))
            })
            .collect();
        let err = relative(&got, &want);
        assert!(err < 1e-5, "apply is {err:.2e} off the reference");
        Ok(())
    }

    /// A block that writes nothing leaves every stream bit-for-bit as it was.
    #[test]
    fn apply_with_zero_block_is_identity() -> Result<()> {
        let mut rng = StdRng::seed_from_u64(0x7a65);
        let (block, head) = (weights(&mut rng), weights(&mut rng));
        let (branch, _) = load(&block, &head)?;
        let x = tensor(
            &uniform(&mut rng, BATCH * SEQ * N * H, -1.0, 1.0),
            &[BATCH, SEQ, N, H],
        )?;
        for dtype in [DType::F32, DType::BF16] {
            let x = x.to_dtype(dtype)?;
            let out = branch.apply(&x, |u| u.zeros_like())?;
            assert_eq!(out.dtype(), dtype);
            let bits = |t: &Tensor| -> Result<Vec<u32>> {
                Ok(t.to_dtype(DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()?
                    .into_iter()
                    .map(f32::to_bits)
                    .collect())
            };
            assert_eq!(bits(&out)?, bits(&x)?, "{dtype:?} streams moved");
        }
        Ok(())
    }

    /// Half the spacing of bf16 values around `v`, the most one rounding can move it: bf16 keeps
    /// 8 significant bits, so it is `2^(⌊log2 |v|⌋ - 8)`.
    fn half_ulp(v: f64) -> f64 {
        f64::from_bits(v.abs().to_bits() & 0x7ff0_0000_0000_0000) / 256.0
    }

    /// Asserts each bf16 value is the exact result rounded once: within half a bf16 ulp of the
    /// f64 reference, plus the f32 arithmetic's own error, well under an ulp. A second bf16
    /// rounding inside the step would cost up to another half ulp.
    fn assert_rounded_once(what: &str, got: &[f64], want: &[f64]) {
        let scale = want.iter().fold(0f64, |m, v| m.max(v.abs()));
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            let err = (g - w).abs();
            assert!(
                err <= half_ulp(*w) + 1e-6 * scale,
                "{what}[{i}] = {g}, reference {w}: {err:.3e} is more than one rounding"
            );
        }
    }

    /// `silu(r / n)`, the gated mean and the write-back each keep f32 until one final rounding to
    /// bf16, as the reference kernels do. The bound is half a bf16 ulp rather than 1e-5 because
    /// the bf16 rounding is what is under test.
    #[test]
    fn f32_steps_round_once() -> Result<()> {
        let mut rng = StdRng::seed_from_u64(0x726f);
        let mut bf16 = |len: usize, lo: f32, hi: f32, dims: &[usize]| -> Result<Tensor> {
            tensor(&uniform(&mut rng, len, lo, hi), dims)?.to_dtype(DType::BF16)
        };
        let r = bf16(BATCH * SEQ * RANK, -6.0, 6.0, &[BATCH, SEQ, RANK])?;
        let xn = bf16(BATCH * SEQ * N * H, -2.0, 2.0, &[BATCH, SEQ, N, H])?;
        let g = bf16(BATCH * SEQ * N * H, -3.0, 3.0, &[BATCH, SEQ, N, H])?;
        let x = bf16(BATCH * SEQ * N * H, -2.0, 2.0, &[BATCH, SEQ, N, H])?;
        let y = bf16(BATCH * SEQ * H, -2.0, 2.0, &[BATCH, SEQ, H])?;
        let inj = bf16(BATCH * SEQ * N, -8.0, 8.0, &[BATCH, SEQ, N])?;

        let want: Vec<f64> = f64s(&r)?
            .into_iter()
            .map(|v| reference::silu(v, N))
            .collect();
        assert_rounded_once("silu", &f64s(&silu(&r, N)?)?, &want);

        let (xn64, g64) = (f64s(&xn)?, f64s(&g)?);
        let want: Vec<f64> = xn64
            .chunks(N * H)
            .zip(g64.chunks(N * H))
            .flat_map(|(xn, g)| reference::mean(xn, g, H))
            .collect();
        assert_rounded_once("mean", &f64s(&mean(&xn, &g)?)?, &want);

        let (x64, y64, inj64) = (f64s(&x)?, f64s(&y)?, f64s(&inj)?);
        let want: Vec<f64> = x64
            .chunks(N * H)
            .zip(y64.chunks(H))
            .zip(inj64.chunks(N))
            .flat_map(|((x, y), inj)| reference::combine(x, y, inj))
            .collect();
        assert_rounded_once("combine", &f64s(&combine(&x, &y, &inj)?)?, &want);
        Ok(())
    }

    /// The safetensors constructors add the Gemma `+1` the GGUF converter folds in: a branch and a
    /// head built from `w` compute bit for bit what the GGUF loaders compute from `1 + w`.
    #[test]
    fn mixer_new_folds_gemma_one() -> Result<()> {
        let mut rng = StdRng::seed_from_u64(0x676d);
        let (mut block, mut head) = (weights(&mut rng), weights(&mut rng));
        // bf16-exact values, so the safetensors (bf16) and GGUF (f32) twins hold the same numbers
        let exact = |v: &mut Vec<f32>| {
            for x in v.iter_mut() {
                *x = half::bf16::from_f32(*x).to_f32();
            }
        };
        let mut st = std::collections::HashMap::new();
        for (prefix, w) in [("b", &mut block), ("h", &mut head)] {
            for v in [&mut w.norm, &mut w.down, &mut w.up, &mut w.inject] {
                exact(v);
            }
            // the checkpoint keeps w; GGUF keeps 1 + w, which is exact in f32 here
            let gemma: Vec<f32> = w
                .norm
                .iter()
                .map(|x| half::bf16::from_f32(x - 1.0).to_f32())
                .collect();
            w.norm = gemma.iter().map(|x| x + 1.0).collect();
            let bf = |d: &[f32], dims: &[usize]| tensor(d, dims)?.to_dtype(DType::BF16);
            st.insert(format!("{prefix}.hc_norm.weight"), bf(&gemma, &[N * H])?);
            st.insert(
                format!("{prefix}.input_mix_weight_down.weight"),
                bf(&w.down, &[RANK, N * H])?,
            );
            st.insert(
                format!("{prefix}.input_mix_weight_up.weight"),
                bf(&w.up, &[N * H, RANK])?,
            );
            st.insert(
                format!("{prefix}.block_inject_weight.weight"),
                bf(&w.inject, &[N, N * H])?,
            );
        }
        let dir = tempfile::tempdir().map_err(hanzo_ml::Error::msg)?;
        let path = dir.path().join("hyper.safetensors");
        hanzo_ml::safetensors::save(&st, &path)?;
        let vb = unsafe {
            hanzo_quant::ShardedSafeTensors::sharded(
                &[&path],
                DType::F32,
                &Device::Cpu,
                None,
                std::sync::Arc::new(|_| true),
            )?
        };
        let (gguf_branch, gguf_head) = load(&block, &head)?;
        let branch = Branch::new(&vb.pp("b"), N, EPS)?;
        let mixer = Mixer::new(&vb.pp("h"), N, EPS)?;

        let bits = |t: &Tensor| -> Result<Vec<u32>> {
            Ok(t.to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?
                .into_iter()
                .map(f32::to_bits)
                .collect())
        };
        let x = tensor(
            &uniform(&mut rng, BATCH * SEQ * N * H, -1.0, 1.0),
            &[BATCH, SEQ, N, H],
        )?;
        assert_eq!(
            bits(branch.mixer.norm.weight())?,
            bits(gguf_branch.mixer.norm.weight())?,
            "norm weight"
        );
        for (what, got, want) in [
            ("branch", &branch.mixer, &gguf_branch.mixer),
            ("head", &mixer, &gguf_head),
        ] {
            let g = got.mix(&got.norm(&x)?)?;
            let w = want.mix(&want.norm(&x)?)?;
            assert_eq!(bits(&g)?, bits(&w)?, "{what} mix");
        }
        let block_fn = |u: &Tensor| u.affine(0.5, 0.0);
        assert_eq!(
            bits(&branch.apply(&x, block_fn)?)?,
            bits(&gguf_branch.apply(&x, block_fn)?)?,
            "branch apply"
        );
        Ok(())
    }

    #[test]
    fn expand_repeats_the_embedding() -> Result<()> {
        let e = Tensor::arange(0f32, (BATCH * SEQ * H) as f32, &Device::Cpu)?
            .reshape((BATCH, SEQ, H))?;
        let x = expand(&e, N)?;
        assert_eq!(x.dims(), &[BATCH, SEQ, N, H]);
        for s in 0..N {
            assert_eq!(
                x.narrow(2, s, 1)?.squeeze(2)?.to_vec3::<f32>()?,
                e.to_vec3::<f32>()?
            );
        }
        Ok(())
    }

    /// A GGUF branch with merged `{prefix}_down_inject.weight` (`[rank + n, n·h]`) produces the
    /// same `(u, inj)` output, `input`, and `apply` result as separate `_down` and `_inject`.
    #[test]
    fn merged_down_inject_matches_split() -> Result<()> {
        let mut rng = StdRng::seed_from_u64(0x6d65);
        let (block, head) = (weights(&mut rng), weights(&mut rng));
        let (split, _) = load(&block, &head)?;

        let mut down_inject = Vec::with_capacity((RANK + N) * N * H);
        down_inject.extend_from_slice(&block.down);
        down_inject.extend_from_slice(&block.inject);

        let owned = [
            (
                "blk.0.hc_attn_norm.weight",
                QTensor::quantize(&tensor(&block.norm, &[N * H])?, GgmlDType::F32)?,
            ),
            (
                "blk.0.hc_attn_down_inject.weight",
                QTensor::quantize(&tensor(&down_inject, &[RANK + N, N * H])?, GgmlDType::F32)?,
            ),
            (
                "blk.0.hc_attn_up.weight",
                QTensor::quantize(&tensor(&block.up, &[N * H, RANK])?, GgmlDType::F32)?,
            ),
        ];
        let tensors: Vec<(&str, &QTensor)> = owned.iter().map(|(n, t)| (*n, t)).collect();
        let dir = tempfile::tempdir().map_err(hanzo_ml::Error::msg)?;
        let path = dir.path().join("hyper_merged.gguf");
        let arch = gguf_file::Value::String("qwen35moe".to_string());
        let mut file = std::fs::File::create(&path).map_err(hanzo_ml::Error::msg)?;
        gguf_file::write(&mut file, &[("general.architecture", &arch)], &tensors)?;

        let mut files = [std::fs::File::open(&path).map_err(hanzo_ml::Error::msg)?];
        let mut readers: Vec<&mut std::fs::File> = files.iter_mut().collect();
        let mut ct = Content::from_readers(&mut readers)?;
        let merged = Branch::from_gguf(&mut ct, "blk.0.hc_attn", N, EPS, &Device::Cpu)?;

        assert!(split.inject.is_some());
        assert!(merged.inject.is_none());

        let x = tensor(
            &uniform(&mut rng, BATCH * SEQ * N * H, -1.0, 1.0),
            &[BATCH, SEQ, N, H],
        )?;
        let (u_split, inj_split) = split.mix(&x)?;
        let (u_merged, inj_merged) = merged.mix(&x)?;

        let u_err = relative(&f64s(&u_merged)?, &f64s(&u_split)?);
        let inj_err = relative(&f64s(&inj_merged)?, &f64s(&inj_split)?);
        assert!(u_err < 1e-6, "merged u differs by {u_err:.2e}");
        assert!(inj_err < 1e-6, "merged inj differs by {inj_err:.2e}");

        let in_err = relative(&f64s(&merged.input(&x)?)?, &f64s(&split.input(&x)?)?);
        assert!(in_err < 1e-6, "merged input differs by {in_err:.2e}");

        let block_fn = |u: &Tensor| u.affine(0.5, 0.0);
        let app_err = relative(
            &f64s(&merged.apply(&x, block_fn)?)?,
            &f64s(&split.apply(&x, block_fn)?)?,
        );
        assert!(app_err < 1e-6, "merged apply differs by {app_err:.2e}");
        Ok(())
    }

    /// Fused CUDA Hyper-Connection mixer (`hc_ndn_unquant` + `hc_u2_unquant`) matches the f64
    /// reference across BF16, F16, and F32 for chained `apply_deferred` + `mix_from_x_deferred`.
    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_fused_hc_apply_deferred_matches_reference() -> Result<()> {
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        let n = 4usize;
        let h = 256usize;
        let rank = 64usize;
        let eps = 1e-6f32;
        let mut rng = StdRng::seed_from_u64(0x4843_c0da);

        let make_branch = |rng: &mut StdRng, dtype: DType| -> Result<(Branch, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>)> {
            let norm_f = uniform(rng, n * h, 0.6, 1.2);
            let down_f = uniform(rng, rank * n * h, -0.15, 0.15);
            let inj_f = uniform(rng, n * n * h, -0.2, 0.2);
            let up_f = uniform(rng, n * h * rank, -0.8, 0.8);
            let mut di_f = Vec::with_capacity((rank + n) * n * h);
            di_f.extend_from_slice(&down_f);
            di_f.extend_from_slice(&inj_f);

            let norm_t = Tensor::from_vec(norm_f.clone(), (n, h), &dev)?;
            let di_t = Tensor::from_vec(di_f, (rank + n, n * h), &dev)?.to_dtype(dtype)?;
            let up_t = Tensor::from_vec(up_f, (n * h, rank), &dev)?.to_dtype(dtype)?;

            let di_exact = f64s(&di_t.to_device(&Device::Cpu)?)?;
            let (down_exact, inj_exact) = di_exact.split_at(rank * n * h);
            let up_exact = f64s(&up_t.to_device(&Device::Cpu)?)?;

            let down_lin: Arc<dyn QuantMethod> = Arc::new(hanzo_quant::UnquantLinear::new(
                hanzo_quant::QuantMethodConfig::Unquantized(hanzo_nn::Linear::new(di_t, None)),
            )?);
            let up_lin: Arc<dyn QuantMethod> = Arc::new(hanzo_quant::UnquantLinear::new(
                hanzo_quant::QuantMethodConfig::Unquantized(hanzo_nn::Linear::new(up_t, None)),
            )?);
            let branch = Branch {
                mixer: Mixer {
                    norm: Norm::new(norm_t, eps)?,
                    down: down_lin,
                    up: up_lin,
                    rank,
                },
                inject: None,
            };
            Ok((
                branch,
                widen(&norm_f),
                down_exact.to_vec(),
                inj_exact.to_vec(),
                up_exact,
            ))
        };

        let make_head = |rng: &mut StdRng, dtype: DType| -> Result<(Mixer, Vec<f64>, Vec<f64>, Vec<f64>)> {
            let norm_f = uniform(rng, n * h, 0.6, 1.2);
            let down_f = uniform(rng, rank * n * h, -0.15, 0.15);
            let up_f = uniform(rng, n * h * rank, -0.8, 0.8);
            let norm_t = Tensor::from_vec(norm_f.clone(), (n, h), &dev)?;
            let down_t = Tensor::from_vec(down_f, (rank, n * h), &dev)?.to_dtype(dtype)?;
            let up_t = Tensor::from_vec(up_f, (n * h, rank), &dev)?.to_dtype(dtype)?;
            let down_exact = f64s(&down_t.to_device(&Device::Cpu)?)?;
            let up_exact = f64s(&up_t.to_device(&Device::Cpu)?)?;
            let down_lin: Arc<dyn QuantMethod> = Arc::new(hanzo_quant::UnquantLinear::new(
                hanzo_quant::QuantMethodConfig::Unquantized(hanzo_nn::Linear::new(down_t, None)),
            )?);
            let up_lin: Arc<dyn QuantMethod> = Arc::new(hanzo_quant::UnquantLinear::new(
                hanzo_quant::QuantMethodConfig::Unquantized(hanzo_nn::Linear::new(up_t, None)),
            )?);
            Ok((
                Mixer {
                    norm: Norm::new(norm_t, eps)?,
                    down: down_lin,
                    up: up_lin,
                    rank,
                },
                widen(&norm_f),
                down_exact,
                up_exact,
            ))
        };

        for dtype in [DType::F32, DType::F16, DType::BF16] {
            let tol = match dtype {
                DType::F32 => 1e-4,
                DType::F16 => 5e-3,
                DType::BF16 => 2.5e-2,
                _ => unreachable!(),
            };
            let (b0, n0, d0, i0, u0) = make_branch(&mut rng, dtype)?;
            let (b1, n1, d1, i1, u1) = make_branch(&mut rng, dtype)?;
            let (head, nh, dh, uh) = make_head(&mut rng, dtype)?;

            for batch in [1usize, 4] {
                let x_raw = uniform(&mut rng, batch * n * h, -1.0, 1.0);
                let x = Tensor::from_vec(x_raw, (batch, 1, n, h), &dev)?.to_dtype(dtype)?;
                let x_exact = f64s(&x.to_device(&Device::Cpu)?)?;

                // Chained deferred execution: Branch 0 -> Branch 1 -> Head mixer
                let (x0, p0) = b0.apply_deferred(x.clone(), None, |u| u.affine(0.4, 0.0))?;
                assert!(p0.is_some(), "CUDA fused apply_deferred must return PendingWrite");
                let (x1, p1) = b1.apply_deferred(x0, p0, |u| u.affine(-0.3, 0.0))?;
                assert!(p1.is_some(), "CUDA fused apply_deferred must return PendingWrite");
                let (u_head, x_final) = head.mix_from_x_deferred(x1, p1)?;

                let got_u = f64s(&u_head.to_device(&Device::Cpu)?)?;
                let got_x = f64s(&x_final.to_device(&Device::Cpu)?)?;

                let mut want_x = Vec::with_capacity(x_exact.len());
                let mut want_u = Vec::with_capacity(batch * h);
                for row in x_exact.chunks(n * h) {
                    let xn0 = reference::norm(row, &n0, h, f64::from(eps));
                    let y0: Vec<f64> = reference::mix(&xn0, &d0, &u0, h)
                        .into_iter()
                        .map(|v| v * 0.4)
                        .collect();
                    let r1 = reference::combine(row, &y0, &reference::linear(&i0, &xn0));

                    let xn1 = reference::norm(&r1, &n1, h, f64::from(eps));
                    let y1: Vec<f64> = reference::mix(&xn1, &d1, &u1, h)
                        .into_iter()
                        .map(|v| v * -0.3)
                        .collect();
                    let r2 = reference::combine(&r1, &y1, &reference::linear(&i1, &xn1));

                    let xnh = reference::norm(&r2, &nh, h, f64::from(eps));
                    let uh_row = reference::mix(&xnh, &dh, &uh, h);
                    want_x.extend_from_slice(&r2);
                    want_u.extend_from_slice(&uh_row);
                }

                let err_x = relative(&got_x, &want_x);
                let err_u = relative(&got_u, &want_u);
                assert!(
                    err_x < tol,
                    "CUDA fused HC x_final ({dtype:?}, B={batch}) rel_err={err_x:.3e} >= {tol}"
                );
                assert!(
                    err_u < tol,
                    "CUDA fused HC u_head ({dtype:?}, B={batch}) rel_err={err_u:.3e} >= {tol}"
                );
            }
        }
        Ok(())
    }
}
