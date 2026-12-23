#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

//! zen6 (Qwen3.8-Flash-Next) from its GGUF.
//!
//! Qwen3.5's blocks (gated attention, gated delta-net, 512-expert MoE with a shared expert) joined
//! by `n`-stream hyper-connections in place of RMSNorm residuals, and a hashed n-gram memory added
//! to the streams before one layer. The head's hyper-connection mixer is the output norm.
//!
//! Every attention layer carries a sparse-attention (QSA) indexer that keeps at most its token
//! budget of keys per query ([`qsa`]), from either door. The context is the checkpoint's own (the
//! GGUF's `context_length`, the config's `max_position_embeddings`), or that times the YaRN factor
//! it declares: the GGUF's `rope.scaling.*` keys, which the serve flag `--rope-yarn-factor` writes
//! for a file that has none, or `rope_parameters` with `rope_type` `yarn`.

use std::sync::{Arc, Mutex};

use hanzo_ml::{DType, Device, Result, Tensor};
use hanzo_nn::{Embedding, Module};
use hanzo_quant::{QuantMethod, ShardedVarBuilder};

use crate::device_map::{DeviceMappedMask, DeviceMapper};
use crate::gguf::Content;
use crate::kv_cache::{
    HybridCache, HybridCacheConfig, HybridLayerCache, HybridLayerType, RecurrentLayerConfig,
};
use crate::layers::{CausalMaskConfig, CausalMasker, Qwen3VLRotaryEmbedding, Yarn};
use crate::layers_masker::PastKvLenCache;
#[cfg(any(feature = "cuda", feature = "rocm"))]
use crate::models::gdn::forward_pooled_direct;
use crate::models::gdn::{forward_pooled, forward_pooled_masked, PoolSlots};
use crate::models::hyper::{expand, Branch, Mixer};
use crate::models::ngram::{Hash, Ngram};
use crate::models::qsa;
use crate::models::quantized_qwen3_5_moe::{
    gguf_qmm, text_mrope, verify_arch, FusedMoe, GatedFullAttention, LayerImpl, PropsGGUF,
    QGatedDeltaNet,
};
use crate::models::zen7_loop::{Shape as LoopShape, Zen7Loop};
use crate::paged_attention::{AttentionImplementation, PagedAttention};
use crate::pipeline::text_models_inputs_processor::PagedAttentionInputMetadata;
use crate::pipeline::{extract_logits, EitherCache};
use crate::recurrence::{self, Limits, Unroll};
use crate::utils::gguf_metadata::ContentMetadata;
use crate::utils::model_config as ModelConfig;
use crate::utils::progress::{new_multi_progress, NiceProgressBar};

pub(crate) const ARCH: &str = "zen6";

/// One decoder layer: a mixing block (attention or gated delta-net) and the MoE, each behind its
/// own hyper-connection branch, and on one layer the n-gram block in front of them.
struct Layer {
    phys_layer: usize,
    mix: LayerImpl,
    /// An attention layer's sparse-attention indexer.
    index: Option<qsa::Indexer>,
    attn: Branch,
    ffn: Branch,
    moe: FusedMoe,
    ngram: Option<Ngram>,
}

/// A mixing block's input (carrying a zero probe whose gradient is the input's) and output.
#[derive(Default)]
struct BlockTap {
    input: Option<Tensor>,
    output: Option<Tensor>,
    probe: Option<hanzo_ml::Var>,
    out_probe: Option<hanzo_ml::Var>,
}

impl BlockTap {
    /// `u` with this tap's probe added.
    fn enter(tap: Option<&mut Self>, u: &Tensor) -> Result<Tensor> {
        let Some(tap) = tap else {
            return Ok(u.clone());
        };
        let probe = hanzo_ml::Var::zeros(u.shape(), u.dtype(), u.device())?;
        let v = (u + probe.as_tensor())?;
        tap.input = Some(v.clone());
        tap.probe = Some(probe);
        Ok(v)
    }

    /// `r` with this tap's output probe added.
    fn leave(tap: Option<&mut Self>, r: Tensor) -> Result<Tensor> {
        let Some(tap) = tap else {
            return Ok(r);
        };
        let probe = hanzo_ml::Var::zeros(r.shape(), r.dtype(), r.device())?;
        let v = (&r + probe.as_tensor())?;
        tap.output = Some(v.clone());
        tap.out_probe = Some(probe);
        Ok(v)
    }
}

/// What [`ModelWeights::forward_taps`] saw.
#[derive(Default)]
pub struct Taps {
    pub layers: Vec<(Tensor, hanzo_ml::Var)>,
    /// Each layer's streams after its mixing block.
    pub mids: Vec<Tensor>,
    /// Each layer's mixing block: its input (after the hyper-connection mix) and its output.
    pub blocks: Vec<(Tensor, Tensor, hanzo_ml::Var, hanzo_ml::Var)>,
    pub head: Option<Tensor>,
}

/// Activation checkpointing. The first forward keeps only each layer's input and drops the layer's
/// graph; the second recomputes the layers last to first, each under its own graph, and hands
/// the adapter gradients to `sink`.
enum Ckpt {
    Forward {
        inputs: Vec<Tensor>,
        last: Option<hanzo_ml::Var>,
    },
    Backward {
        inputs: Vec<Tensor>,
        cotangent: Tensor,
        vars: Vec<hanzo_ml::Var>,
        sink: Vec<Option<Tensor>>,
    },
}

/// What one forward hands every layer.
struct Step<'a> {
    cache: &'a mut HybridCache,
    slots: &'a dyn Fn() -> Result<PoolSlots<'a>>,
    trail: bool,
    mask: &'a DeviceMappedMask,
    cos_sin: &'a (Tensor, Tensor),
    paged: Option<&'a (Vec<(Tensor, Tensor)>, &'a PagedAttentionInputMetadata)>,
    /// The next attention layer's ordinal in the paged cache.
    kv_layer: usize,
    /// The n-gram embeddings of this forward, and the side pool holding the conv history.
    ngram: Option<&'a Tensor>,
    side: usize,
    /// Where indexed attention layers find their sequences and index caches.
    index: Option<Index<'a>>,
    /// When `Some`, captures the pre-attention hyper-connection block input `u` (`[B, S, H]`)
    /// for DFlash2 speculative decoding without any extra projection.
    capture_attn_in: Option<Option<Tensor>>,
    /// When `Some`, captures the streams after the mixing block, before the MoE branch.
    tap_mid: Option<Option<Tensor>>,
    /// When `Some`, captures the mixing block's input and output.
    tap_block: Option<BlockTap>,
    /// Request-pinned shared MoDE selection used by both sparse rows and low-rank `ple_value`.
    overlay_selection: Option<&'a crate::memory::OverlaySelection>,
    /// The loop's bias on the router logits of the layer being run.
    router_bias: Option<Tensor>,
    /// Per-batch-row pinned SwitchLinear MoE LoRA adapters (empty when no adapter is active).
    adapters: &'a [Option<Arc<crate::models::zen7_adapters::LoadedSwitchLinearAdapter>>],
    /// Per-batch-row pinned ordered CompressedDeltaBundle dense residual stacks (empty when inactive).
    deltas: &'a [crate::models::zen7_adapters::RowDeltaStack],
    /// Optional per-batch-row active mask for higher recurrence passes (`pass > 0`) when a
    /// continuous batch mixes different pass depths (e.g. `rows = [1, 3]`). Inactive rows
    /// (`false`) must never mutate or advance their higher-pass recurrent pool slots.
    active_rows: Option<Vec<bool>>,
    /// Optional Zen 8 Eviction-to-TTT-MLP config & loaded overlay (active on eager QSA sliding
    /// window when [`crate::kv_cache::Zen8TttConfig::global`] is enabled).
    zen8_ttt: Option<(
        &'a crate::kv_cache::Zen8TttConfig,
        &'a crate::kv_cache::Zen8TttOverlay,
    )>,
}

/// A QSA forward: its sequences, the eager index caches from `eager` on in the hybrid cache, and
/// the paged index entries from `paged` on in the paged cache, one per attention layer in order.
struct Index<'a> {
    batch: &'a qsa::Batch,
    eager: usize,
    paged: usize,
}

impl Layer {
    /// Layer `i` at `lvb` (`...layers.{i}`) of a safetensors snapshot.
    #[allow(clippy::too_many_arguments)]
    fn new(
        i: usize,
        lvb: &ShardedVarBuilder,
        prefix: &str,
        folded: bool,
        cfg: &crate::models::zen6::Config,
        weights: &[std::path::PathBuf],
        rotary: Arc<Qwen3VLRotaryEmbedding>,
        attention_mechanism: AttentionImplementation,
        dtype: DType,
        allow_fused_nvfp4: bool,
    ) -> Result<Self> {
        use crate::models::ngram::{AfqTable, Fp8Table, Table};
        let text = cfg.text();
        let props = cfg.props()?;
        let quant = cfg.quant()?;
        let eps = props.rms_norm_eps;
        let dev = lvb.device().clone();
        let mix = if text.attention(i) {
            let paged = match attention_mechanism {
                AttentionImplementation::PagedAttention => {
                    Some(PagedAttention::new(props.head_dim, &dev, None)?)
                }
                AttentionImplementation::Eager => None,
            };
            LayerImpl::FullAttention(GatedFullAttention::new_with_folded(
                &lvb.pp("self_attn"),
                &props,
                &quant,
                rotary,
                paged,
                &dev,
                dtype,
                folded,
            )?)
        } else {
            LayerImpl::LinearAttention(QGatedDeltaNet::new(&lvb.pp("linear_attn"), &props, &quant)?)
        };
        let index = if text.attention(i) {
            Some(qsa::Indexer::new_with_quant(
                &lvb.pp("self_attn").pp("indexer"),
                text.qsa()?,
                text.hidden_size,
                f64::from(eps),
                &quant,
                folded,
            )?)
        } else {
            None
        };
        let ngram = if i == text.ple_layer()? {
            let ple_vb = lvb.pp("ple");
            let ple_emb_vb = ple_vb.pp("ple_embedding");
            let hash = if ple_emb_vb.contains_tensor("layer_multipliers") {
                Hash::new(&ple_emb_vb, text.eos_token_id, text.heads_per_ngram)?
            } else {
                Hash::from_config(text)?
            };
            let table_prefix = format!("{prefix}.layers.{i}.ple.ple_embedding.ngram_embedding");
            let table = if ple_emb_vb.contains_tensor("ngram_embedding.0.scales") {
                let Some(qcfg) = quant
                    .as_ref()
                    .filter(|q| matches!(q, hanzo_quant::QuantizedConfig::Afq { .. }))
                else {
                    hanzo_ml::bail!("AFQ n-gram table found without AFQ quantization config");
                };
                let head0 = format!("{table_prefix}.0");
                let Some((bits, group_size)) = qcfg.afq_at(&head0) else {
                    hanzo_ml::bail!("{head0} missing AFQ recipe");
                };
                Table::Afq(AfqTable::open_shared(
                    weights,
                    &table_prefix,
                    text.ngram_heads(),
                    bits,
                    group_size,
                )?)
            } else {
                Table::Fp8(Fp8Table::open_shared(weights, &table_prefix)?)
            };
            Some(Ngram::new_with_quant(
                &ple_vb,
                hash,
                table,
                f64::from(eps),
                &quant,
                folded,
                text.ple_embed_dim,
                text.hidden_size,
                text.hc_count,
            )?)
        } else {
            None
        };
        Ok(Self {
            phys_layer: i,
            mix,
            index,
            attn: Branch::new_with_quant(
                &lvb.pp("attn_hyper_connection"),
                text.hc_count,
                eps,
                &quant,
                folded,
            )?,
            ffn: Branch::new_with_quant(
                &lvb.pp("mlp_hyper_connection"),
                text.hc_count,
                eps,
                &quant,
                folded,
            )?,
            moe: FusedMoe::new_with_fused_nvfp4(
                &lvb.pp("mlp"),
                &props,
                &quant,
                dtype,
                allow_fused_nvfp4,
            )?,
            ngram,
        })
    }

    /// This layer over the streams `x` `[b, s, n, h]`, carrying an optional deferred residual
    /// write-back from the previous branch.
    fn forward(
        &self,
        i: usize,
        x: Tensor,
        mut pending: Option<crate::models::hyper::PendingWrite>,
        step: &mut Step<'_>,
    ) -> Result<(Tensor, Option<crate::models::hyper::PendingWrite>)> {
        let prof = zen7_prof::enabled() && x.dim(1)? == 1;
        let phys = self.phys_layer;
        let deltas = step.deltas;
        let mut x = x;
        if let Some(ngram) = &self.ngram {
            x = crate::models::hyper::flush_pending(x, pending.take())?;
            let t0 = zen7_prof::begin(prof, x.device())?;
            let Some(HybridLayerCache::Recurrent(pool)) = step.cache.get_mut(step.side) else {
                hanzo_ml::bail!("hybrid cache has no n-gram pool at {}", step.side);
            };
            let Some(g) = step.ngram else {
                hanzo_ml::bail!("layer {i} needs the n-gram embeddings");
            };
            let g = g.to_device(x.device())?;
            let delta = forward_pooled(pool, (step.slots)()?, step.side, step.trail, |cache| {
                ngram.forward_with_selection(&x, &g, cache, step.overlay_selection)
            })?;
            // The served graph adds the f32 delta inside one kernel and rounds only the sum.
            x = (x.to_dtype(DType::F32)? + delta)?.to_dtype(x.dtype())?;
            zen7_prof::end(t0, x.device(), &zen7_prof::NGRAM_NS)?;
        }
        let (x_mid, pending_mid) = match &self.mix {
            LayerImpl::FullAttention(attn) => match (&self.index, &step.index) {
                (Some(indexer), Some(index)) => {
                    let ordinal = step.kv_layer;
                    step.kv_layer += 1;
                    let paged = match step.paged {
                        Some((kv, meta)) => {
                            match (kv.get(ordinal), kv.get(index.paged + ordinal)) {
                                (Some(main), Some(rows)) => Some((main, rows, *meta)),
                                _ => hanzo_ml::bail!(
                                    "the paged cache has no QSA index for layer {i}"
                                ),
                            }
                        }
                        None => None,
                    };
                    let t_hc = zen7_prof::begin(prof, x.device())?;
                    let capture_slot = step.capture_attn_in.as_mut();
                    let mut tap_block = step.tap_block.as_mut();
                    let eager_sliding_cfg = if paged.is_none() {
                        crate::kv_cache::QsaSlidingWindowConfig::global()
                    } else {
                        None
                    };
                    let out = if let Some(sw_cfg) = eager_sliding_cfg {
                        let ratio = indexer.cfg().ratio();
                        let zones = sw_cfg.aligned_zones(ratio)?;
                        if step.cache.qsa_sliding.len() <= ordinal {
                            step.cache.qsa_sliding.resize_with(ordinal + 1, || None);
                        }
                        let sliding_slot = &mut step.cache.qsa_sliding[ordinal];
                        if sliding_slot.as_ref().is_none_or(|st| st.zones != zones) {
                            *sliding_slot =
                                Some(crate::kv_cache::QsaSlidingLayerState::new(sw_cfg, ratio)?);
                        }
                        let sliding = sliding_slot.as_mut().unwrap();
                        let b_sz = x.dim(0)?;
                        let ttt_pair = if let Some((ttt_cfg, ttt_ov)) = step.zen8_ttt {
                            if let Some(ttt_w) = ttt_ov.layer(phys, ordinal) {
                                if step.cache.zen8_ttt.len() <= ordinal {
                                    step.cache.zen8_ttt.resize_with(ordinal + 1, || None);
                                }
                                let ttt_slot = &mut step.cache.zen8_ttt[ordinal];
                                if ttt_slot
                                    .as_ref()
                                    .is_none_or(|st| !st.matches_shape(ttt_w, b_sz))
                                {
                                    *ttt_slot = Some(crate::kv_cache::Zen8TttLayerState::new(
                                        ttt_w,
                                        ttt_cfg.clone(),
                                        b_sz,
                                    )?);
                                }
                                Some((ttt_w, ttt_slot.as_mut().unwrap()))
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        let (layers, sides) = step.cache.caches.split_at_mut(index.eager);
                        let (
                            Some(HybridLayerCache::Attention(kv)),
                            Some(HybridLayerCache::Attention(rows)),
                        ) = (layers.get_mut(i), sides.get_mut(ordinal))
                        else {
                            hanzo_ml::bail!(
                                "hybrid cache layer {i} has no attention or index cache"
                            );
                        };
                        self.attn.apply_deferred(x, pending, |u| {
                            if let Some(slot) = capture_slot {
                                *slot = Some(u.clone());
                            }
                            let u = &BlockTap::enter(tap_block.as_deref_mut(), u)?;
                            let t_att = zen7_prof::begin(prof, u.device())?;
                            let r = qsa::forward_sliding_with_deltas(
                                attn, indexer, u, kv, rows, sliding, phys, deltas, ttt_pair,
                            )?;
                            zen7_prof::end(t_att, r.device(), &zen7_prof::ATTN_NS)?;
                            BlockTap::leave(tap_block.as_deref_mut(), r)
                        })?
                    } else {
                        let (layers, sides) = step.cache.caches.split_at_mut(index.eager);
                        let (
                            Some(HybridLayerCache::Attention(kv)),
                            Some(HybridLayerCache::Attention(rows)),
                        ) = (layers.get_mut(i), sides.get_mut(ordinal))
                        else {
                            hanzo_ml::bail!(
                                "hybrid cache layer {i} has no attention or index cache"
                            );
                        };
                        let mask = step.mask.get(x.device());
                        let (cos_sin, batch) = (step.cos_sin, index.batch);
                        let store = qsa::Store {
                            kv,
                            index: rows,
                            paged,
                        };
                        self.attn.apply_deferred(x, pending, |u| {
                            if let Some(slot) = capture_slot {
                                *slot = Some(u.clone());
                            }
                            let u = &BlockTap::enter(tap_block.as_deref_mut(), u)?;
                            let t_att = zen7_prof::begin(prof, u.device())?;
                            let r = qsa::forward_with_deltas(
                                attn, indexer, u, &mask, cos_sin, batch, store, phys, deltas,
                            )?;
                            zen7_prof::end(t_att, r.device(), &zen7_prof::ATTN_NS)?;
                            BlockTap::leave(tap_block.as_deref_mut(), r)
                        })?
                    };
                    zen7_prof::end(t_hc, out.0.device(), &zen7_prof::ATTN_BRANCH_NS)?;
                    out
                }
                (None, _) => {
                    let paged = step
                        .paged
                        .map(|(kv_cache, meta)| (kv_cache[step.kv_layer].clone(), *meta));
                    step.kv_layer += 1;
                    let Some(HybridLayerCache::Attention(kv_cache)) = step.cache.get_mut(i) else {
                        hanzo_ml::bail!("hybrid cache layer {i} is not attention");
                    };
                    let mask = step.mask.get(x.device());
                    let cos_sin = step.cos_sin;
                    let capture_slot = step.capture_attn_in.as_mut();
                    let mut tap_block = step.tap_block.as_mut();
                    self.attn.apply_deferred(x, pending, |u| {
                        if let Some(slot) = capture_slot {
                            *slot = Some(u.clone());
                        }
                        let u = &BlockTap::enter(tap_block.as_deref_mut(), u)?;
                        let r = attn.forward_with_deltas(
                            u, &mask, cos_sin, kv_cache, paged, phys, deltas,
                        )?;
                        BlockTap::leave(tap_block.as_deref_mut(), r)
                    })?
                }
                (Some(_), None) => hanzo_ml::bail!("layer {i}'s indexer outside a QSA forward"),
            },
            LayerImpl::LinearAttention(gdn) => {
                let Some(HybridLayerCache::Recurrent(pool)) = step.cache.get_mut(i) else {
                    hanzo_ml::bail!("hybrid cache layer {i} is not recurrent");
                };
                let slots = (step.slots)()?;
                let trail = step.trail;
                let active_rows = step.active_rows.as_deref();
                let t_hc = zen7_prof::begin(prof, x.device())?;
                let capture_slot = step.capture_attn_in.as_mut();
                let mut tap_block = step.tap_block.as_mut();
                let out = self.attn.apply_deferred(x, pending, |u| {
                    if let Some(slot) = capture_slot {
                        *slot = Some(u.clone());
                    }
                    let u = &BlockTap::enter(tap_block.as_deref_mut(), u)?;
                    let t_gdn = zen7_prof::begin(prof, u.device())?;
                    #[cfg(any(feature = "cuda", feature = "rocm"))]
                    let r = match slots {
                        PoolSlots::Many { device, host }
                            if active_rows.is_none()
                                && !trail
                                && u.dim(1)? == 1
                                && !u.track_op()
                                && host
                                    .iter()
                                    .all(|&id| pool.get_seqlen_offset(id as usize) > 0) =>
                        {
                            pool.ensure_materialized()?;
                            if gdn.supports_indexed_decode(pool) {
                                forward_pooled_direct(
                                    pool,
                                    device,
                                    host,
                                    i,
                                    |conv_pool, rec_pool, slot_ids| {
                                        gdn.forward_indexed_decode_with_deltas(
                                            u, conv_pool, rec_pool, slot_ids, phys, deltas,
                                        )
                                    },
                                )?
                            } else {
                                forward_pooled_masked(
                                    pool,
                                    PoolSlots::Many { device, host },
                                    i,
                                    trail,
                                    active_rows,
                                    |cache| gdn.forward_with_deltas(u, cache, phys, deltas),
                                )?
                            }
                        }
                        other => {
                            forward_pooled_masked(pool, other, i, trail, active_rows, |cache| {
                                if u.track_op() {
                                    // The pool takes the final state in place after this forward; a view
                                    // of it saved for the backward pass would be read overwritten.
                                    cache.conv_state = cache.conv_state.copy()?;
                                    cache.recurrent_state = cache.recurrent_state.copy()?;
                                }
                                gdn.forward_with_deltas(u, cache, phys, deltas)
                            })?
                        }
                    };
                    #[cfg(not(any(feature = "cuda", feature = "rocm")))]
                    let r = forward_pooled_masked(pool, slots, i, trail, active_rows, |cache| {
                        if u.track_op() {
                            // The pool takes the final state in place after this forward; a view
                            // of it saved for the backward pass would be read overwritten.
                            cache.conv_state = cache.conv_state.copy()?;
                            cache.recurrent_state = cache.recurrent_state.copy()?;
                        }
                        gdn.forward_with_deltas(u, cache, phys, deltas)
                    })?;
                    zen7_prof::end(t_gdn, r.device(), &zen7_prof::GDN_NS)?;
                    BlockTap::leave(tap_block.as_deref_mut(), r)
                })?;
                zen7_prof::end(t_hc, out.0.device(), &zen7_prof::GDN_BRANCH_NS)?;
                out
            }
        };
        let (x_mid, pending_mid) = if let Some(slot) = step.tap_mid.as_mut() {
            let flushed = crate::models::hyper::flush_pending(x_mid, pending_mid)?;
            *slot = Some(flushed.clone());
            (flushed, None)
        } else {
            (x_mid, pending_mid)
        };
        let t_ffn = zen7_prof::begin(prof, x_mid.device())?;
        let bias = step.router_bias.clone();
        let adapters = step.adapters;
        let out = self.ffn.apply_deferred(x_mid, pending_mid, |v| {
            let t_moe = zen7_prof::begin(prof, v.device())?;
            let r = self.moe.forward_biased_with_adapters_and_deltas(
                v,
                bias.as_ref(),
                phys,
                adapters,
                deltas,
            )?;
            zen7_prof::end(t_moe, r.device(), &zen7_prof::MOE_NS)?;
            Ok(r)
        })?;
        zen7_prof::end(t_ffn, out.0.device(), &zen7_prof::FFN_BRANCH_NS)?;
        Ok(out)
    }
}

/// Token embedding table: dense tensor for safetensors checkpoints or resident quantized
/// `QTensor` for GGUF checkpoints (eliminates the 1.63-2.03 GiB FP32 dequantize spike at load).
#[derive(Clone)]
pub(crate) enum TokenEmbedding {
    Dense(Embedding),
    Quant {
        weight: Arc<hanzo_ml::quantized::QTensor>,
        vocab: usize,
        hidden: usize,
    },
}

impl TokenEmbedding {
    pub(crate) fn dense(weight: Tensor, hidden: usize) -> Self {
        Self::Dense(Embedding::new(weight, hidden))
    }

    pub(crate) fn quant(weight: hanzo_ml::quantized::QTensor) -> Result<Self> {
        let (vocab, hidden) = weight.shape().dims2()?;
        Ok(Self::Quant {
            weight: Arc::new(weight),
            vocab,
            hidden,
        })
    }

    pub(crate) fn vocab_size(&self) -> Result<usize> {
        match self {
            Self::Dense(e) => e.embeddings().dim(0),
            Self::Quant { vocab, .. } => Ok(*vocab),
        }
    }

    pub(crate) fn hidden_size(&self) -> usize {
        match self {
            Self::Dense(e) => e.hidden_size(),
            Self::Quant { hidden, .. } => *hidden,
        }
    }

    pub(crate) fn dims2(&self) -> Result<(usize, usize)> {
        Ok((self.vocab_size()?, self.hidden_size()))
    }

    pub(crate) fn dtype(&self) -> DType {
        match self {
            Self::Dense(e) => e.embeddings().dtype(),
            Self::Quant { .. } => DType::F32,
        }
    }

    pub(crate) fn forward(&self, ids: &Tensor) -> Result<Tensor> {
        match self {
            Self::Dense(e) => e.forward(ids),
            Self::Quant { weight, .. } => weight.embedding(ids),
        }
    }

    #[cfg(test)]
    pub(crate) fn dequantize_table(&self) -> Result<Tensor> {
        match self {
            Self::Dense(e) => Ok(e.embeddings().clone()),
            Self::Quant { weight, .. } => weight.dequantize(&weight.device()),
        }
    }
}

pub struct ModelWeights {
    pub(crate) tok_embeddings: TokenEmbedding,
    /// Residual streams.
    pub(crate) streams: usize,
    /// The layer whose input the n-gram delta joins.
    ngram_layer: usize,
    layers: Vec<Layer>,
    head: Mixer,
    pub(crate) output: Arc<dyn QuantMethod>,
    pub(crate) rotary: Arc<Qwen3VLRotaryEmbedding>,
    /// The indexer shape every attention layer shares, when the layers carry indexers.
    qsa: Option<qsa::Config>,
    pub device: Device,
    pub cache: EitherCache,
    pub max_seq_len: usize,
    /// Keys the sparse-attention indexer keeps per query (`attention.indexer.top_k`).
    pub indexer_budget: usize,
    mapper: Option<Box<dyn DeviceMapper + Send + Sync>>,
    pub(crate) dtype: DType,
    /// The MTP head every forward feeds while one is attached.
    pub(crate) mtp: crate::models::quantized_zen6_mtp::Slot,
    /// Hidden-state capture for a parallel-block draft (DFlash 2). Off until a draft names layers.
    pub(crate) spec_capture: crate::speculative::HiddenPrefixCapture,
    /// Each layer's output with its zero probe, and the head's input, while a
    /// [`Self::forward_taps`] runs.
    taps: std::sync::Mutex<Option<Taps>>,
    /// When `Some`, captures post-mixing, pre-MoE streams `x_mid` for decoder layers in
    /// `[start_layer..=end_layer]` with zero autograd probes (used by `engine:neural_edit`
    /// single-layer and multi-layer MEMIT-AlphaEdit weight-space editing).
    capture_layer_mids: std::sync::Mutex<Option<(usize, usize, Vec<(usize, Tensor)>)>>,
    /// When `Some`, temporarily overlays an in-memory `CompressedDeltaBundle` strictly for the
    /// duration of an isolated `capture_layers_alphaedit` pass without touching `compressed_deltas`
    /// or active serving requests.
    transient_delta_override: std::sync::Mutex<Option<Arc<hanzo_quant::CompressedDeltaBundle>>>,
    ckpt: std::sync::Mutex<Option<Ckpt>>,
    /// The loop weights and the cache layout of its passes, when the checkpoint ships them and the
    /// server holds cache for more than one pass.
    looped: Option<Looped>,
    /// Cache layers: the decoder's, plus one bank of the span per extra pass.
    cache_layers: usize,
    /// The attention layers' shape and the layers that hold paged K/V (safetensors path, or a
    /// looped GGUF after [`Self::attach_loop_from_dir`]).
    meta: Option<crate::paged_attention::KvLayers<crate::paged_attention::ModelConfigMetadata>>,
    /// GGUF layer/cache metadata retained so [`Self::attach_loop_from_dir`] can expand `cache` and
    /// `meta` for a sibling `zen7_loop_weights.safetensors` sidecar after [`FromGGUF::from_gguf`].
    gguf_props: Option<PropsGGUF>,
    /// Lazy LRU pool of per-expert SwitchLinear MoE LoRA adapters (`zen7-coder`, `zen7-cyber`, ...).
    switch_adapters: Option<Arc<crate::models::zen7_adapters::LazyAdapterPool>>,
    /// Lazy LRU pool of compact dense behavioral / null-space residual bundles (`CompressedDeltaBundle`).
    compressed_deltas: Option<Arc<crate::models::zen7_adapters::CompressedDeltaPool>>,
    /// Base checkpoint directory used for fail-closed `parent_base_sha256` verification.
    base_dir: Option<std::path::PathBuf>,
    /// The `canonical_base_sha256` of the files the loader opened, when the loader measured them.
    base_sha256: Option<String>,
    /// Default SwitchLinear adapter SKU activated when a request specifies no explicit adapter SKU
    /// (used for standalone `--lora` / `LoraGGUF` single-model serving).
    default_adapter_sku: Option<String>,
    /// Default CompressedDeltaBundle SKU (or `+`-delimited ordered DeltaStack) activated when a
    /// request specifies no explicit SKU.
    default_delta_sku: Option<String>,
    /// Monotonic generation bumped on every adapter/delta mount, unmount, default change, or
    /// rollback so captured CUDA/ROCm decode graphs holding older pins are evicted immediately.
    personalization_gen: std::sync::atomic::AtomicU64,
    /// Optional loaded Zen 8 Eviction-to-TTT-MLP overlay (`zen8_overlay.safetensors` or
    /// deterministic orthogonal zero-init fallback when `--zen8-ttt-eviction` is enabled).
    zen8_ttt_overlay: std::sync::Mutex<Option<Arc<crate::kv_cache::Zen8TttOverlay>>>,
}

/// The loop of a loaded model: its weights, the cache layout of its passes, and the pass counts a
/// request may name.
struct Looped {
    mixer: Zen7Loop,
    unroll: Unroll,
    limits: Limits,
}

/// Server default and most passes a request may ask for, from the environment (or auto-enabled up
/// to `MAX_LOOP_PASSES` when `has_loop_weights` is true and no explicit env / `--num-loops` cap
/// was provided). `default` remains 1 so normal requests pay zero loop compute overhead.
fn resolve_pass_limits(has_loop_weights: bool) -> Result<Limits> {
    let read = |name: &str, legacy: &str| -> Result<Option<usize>> {
        match crate::utils::engine_env_var(name, legacy) {
            Ok(v) => v
                .trim()
                .parse::<usize>()
                .ok()
                .filter(|n| *n >= 1)
                .map(Some)
                .ok_or_else(|| hanzo_ml::Error::Msg(format!("{name}={v} is not a pass count"))),
            Err(_) => Ok(None),
        }
    };
    let served = recurrence::served_passes();
    let default = served
        .or(read("ENGINE_ZEN7_PASSES", "HANZO_ZEN7_PASSES")?)
        .unwrap_or(1);
    let max = served
        .or(read("ENGINE_ZEN7_MAX_PASSES", "HANZO_ZEN7_MAX_PASSES")?)
        .unwrap_or_else(|| {
            if has_loop_weights {
                crate::models::zen7_loop::MAX_LOOP_PASSES.max(default)
            } else {
                default
            }
        });
    if default > max {
        hanzo_ml::bail!("ENGINE_ZEN7_PASSES={default} exceeds ENGINE_ZEN7_MAX_PASSES={max}");
    }
    Ok(Limits { default, max })
}

/// Whether `cfg` declares a `zen7_loop` block whose weights file is present beside `weights`.
fn has_loop_weights(cfg: &crate::models::zen6::Config, weights: &[std::path::PathBuf]) -> bool {
    cfg.zen7_loop.as_ref().is_some_and(|lc| {
        weights
            .first()
            .and_then(|w| w.parent())
            .is_some_and(|dir| dir.join(&lc.weights_file).is_file())
    })
}

/// The hybrid cache: one pool per gated delta-net layer (f32 state, conv history in `dtype`),
/// then the n-gram history as a side pool, then `index` eager QSA index caches, one per attention
/// layer when the layers carry indexers.
fn hybrid_cache(
    props: &PropsGGUF,
    layers: usize,
    attention: &dyn Fn(usize) -> bool,
    ngram: &Ngram,
    index: usize,
    dtype: DType,
    device: &Device,
) -> Result<EitherCache> {
    let layer_types: Vec<HybridLayerType> = (0..layers)
        .map(|i| {
            if attention(i) {
                HybridLayerType::Attention
            } else {
                HybridLayerType::Recurrent
            }
        })
        .collect();
    let key_dim = props.num_k_heads * props.head_k_dim;
    let gdn = RecurrentLayerConfig {
        conv_dim: key_dim * 2 + props.num_v_heads * props.head_v_dim,
        conv_width: props.conv_kernel,
        state_dims: vec![props.num_v_heads, props.head_k_dim, props.head_v_dim],
        conv_dtype: dtype,
        state_dtype: DType::F32,
    };
    let recurrent = layer_types
        .iter()
        .filter(|t| **t == HybridLayerType::Recurrent)
        .count();
    let base_recurrent = layer_types
        .iter()
        .take(props.block_count)
        .filter(|t| **t == HybridLayerType::Recurrent)
        .count();
    let lazy_recurrent_from = (layers > props.block_count).then_some(base_recurrent);
    let mut pools = vec![gdn; recurrent];
    pools.push(ngram.pool(dtype)?);
    let cache = HybridCache::new(
        HybridCacheConfig {
            layer_types,
            max_seq_len: props.max_seq_len,
            pools,
            side_kv: index,
            lazy_recurrent_from,
        },
        device,
    )
    .map_err(|e| hanzo_ml::Error::Msg(format!("Failed to create hybrid cache: {e}")))?;
    Ok(EitherCache::Hybrid(Arc::new(Mutex::new(cache))))
}

impl ModelWeights {
    /// The text model of a Qwen3.8-Flash-Next safetensors snapshot (`vb` at its root, `weights`
    /// its files, which the n-gram table maps itself): block-FP8 side layers, NVFP4 experts,
    /// bf16 elsewhere, with the served numerics.
    pub fn new(
        cfg: &crate::models::zen6::Config,
        vb: ShardedVarBuilder,
        weights: &[std::path::PathBuf],
        mapper: Box<dyn DeviceMapper + Send + Sync>,
        attention_mechanism: AttentionImplementation,
        dtype: DType,
    ) -> Result<Self> {
        Self::with_limits(
            cfg,
            vb,
            weights,
            mapper,
            attention_mechanism,
            dtype,
            resolve_pass_limits(has_loop_weights(cfg, weights))?,
        )
    }

    /// [`Self::new`] keeping 3-bank `Banks::Quant` on any layer covered by `adapter_layers` (so
    /// SwitchLinear MoE LoRA deltas apply cleanly on NVFP4) while keeping `Banks::Nvfp4Fused` on
    /// all unadapted layers.
    pub fn new_with_adapter_layers(
        cfg: &crate::models::zen6::Config,
        vb: ShardedVarBuilder,
        weights: &[std::path::PathBuf],
        mapper: Box<dyn DeviceMapper + Send + Sync>,
        attention_mechanism: AttentionImplementation,
        dtype: DType,
        adapter_layers: &[std::ops::RangeInclusive<usize>],
    ) -> Result<Self> {
        Self::with_limits_and_adapter_layers(
            cfg,
            vb,
            weights,
            mapper,
            attention_mechanism,
            dtype,
            resolve_pass_limits(has_loop_weights(cfg, weights))?,
            adapter_layers,
        )
    }

    /// [`Self::new`] holding cache for `limits.max` passes of the checkpoint's loop.
    pub fn with_limits(
        cfg: &crate::models::zen6::Config,
        vb: ShardedVarBuilder,
        weights: &[std::path::PathBuf],
        mapper: Box<dyn DeviceMapper + Send + Sync>,
        attention_mechanism: AttentionImplementation,
        dtype: DType,
        limits: Limits,
    ) -> Result<Self> {
        Self::with_limits_and_adapter_layers(
            cfg,
            vb,
            weights,
            mapper,
            attention_mechanism,
            dtype,
            limits,
            &[],
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn with_limits_and_adapter_layers(
        cfg: &crate::models::zen6::Config,
        vb: ShardedVarBuilder,
        weights: &[std::path::PathBuf],
        mapper: Box<dyn DeviceMapper + Send + Sync>,
        attention_mechanism: AttentionImplementation,
        dtype: DType,
        limits: Limits,
        adapter_layers: &[std::ops::RangeInclusive<usize>],
    ) -> Result<Self> {
        let text = cfg.text();
        let props = cfg.props()?;
        let quant = cfg.quant()?;
        let device = vb.device().clone();
        let eps = props.rms_norm_eps;
        let streams = text.hc_count;
        let ngram_layer = text.ple_layer()?;
        let attention = |i: usize| text.attention(i);
        let prefix = crate::models::zen6::Config::prefix(&vb);
        let folded = crate::models::zen6::Config::is_mlx_folded(&vb, prefix);
        let lm = vb.pp(prefix);

        let t_load_start = std::time::Instant::now();
        let emb_vb = mapper.set_nm_device(lm.pp("embed_tokens"), false);
        let tok_embeddings = match quant.as_ref() {
            Some(q)
                if matches!(q, hanzo_quant::QuantizedConfig::Afq { .. })
                    && emb_vb.contains_tensor("scales") =>
            {
                hanzo_quant::AfqLayer::afq_embed(text.vocab_size, text.hidden_size, q, emb_vb)?
                    .dequantize_w()?
            }
            _ => emb_vb.get((text.vocab_size, text.hidden_size), "weight")?,
        };
        let lm_head_vb = if vb.pp("lm_head").contains_tensor("weight") {
            vb.pp("lm_head")
        } else {
            vb.pp("language_model.lm_head")
        };
        let lm_head_quant = if lm_head_vb.contains_tensor("scales") {
            &quant
        } else {
            &None
        };
        let output = hanzo_quant::linear_no_bias(
            text.hidden_size,
            text.vocab_size,
            lm_head_quant,
            mapper.set_nm_device(lm_head_vb, false),
        )?;
        let head = Mixer::new_with_quant(
            &mapper.set_nm_device(lm.pp("hyper_connection_mixer"), false),
            streams,
            eps,
            &quant,
            folded,
        )?;
        let yarn = text.yarn()?;
        let rotary = Arc::new(Qwen3VLRotaryEmbedding::new_yarn(
            props.rope_freq_base,
            props.rot_dim,
            &device,
            props.mrope_section.clone(),
            yarn,
        )?);
        let embed_ms = t_load_start.elapsed().as_secs_f64() * 1000.0;

        let t_layers = std::time::Instant::now();
        // `hanzo_quant::projection::training()` is thread-local, so keep sequential layer
        // loading during training so every LoRA projection wrapper observes the active context.
        let allow_parallel = !hanzo_quant::projection::training()
            && !matches!(
                std::env::var("HANZO_PARALLEL_LOAD").as_deref(),
                Ok("0" | "false" | "FALSE" | "no" | "NO")
            )
            && (0..props.block_count).all(|i| {
                let d = mapper.device_for(i, false).unwrap_or(&device);
                d.is_metal() || d.is_cpu()
            });
        let load_layer = |i: usize| -> Result<Layer> {
            let lvb = mapper.set_device(i, lm.pp(format!("layers.{i}")), false);
            let dev = lvb.device().clone();
            let rotary = if dev.same_device(&device) {
                rotary.clone()
            } else {
                Arc::new(Qwen3VLRotaryEmbedding::new_yarn(
                    props.rope_freq_base,
                    props.rot_dim,
                    &dev,
                    props.mrope_section.clone(),
                    yarn,
                )?)
            };
            let allow_fused_nvfp4 = !adapter_layers.iter().any(|r| r.contains(&i));
            Layer::new(
                i,
                &lvb,
                prefix,
                folded,
                cfg,
                weights,
                rotary,
                attention_mechanism,
                dtype,
                allow_fused_nvfp4,
            )
        };
        let layers: Vec<Layer> = if allow_parallel && props.block_count > 1 {
            use rayon::prelude::*;
            let threads = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
                .clamp(2, 8);
            match rayon::ThreadPoolBuilder::new().num_threads(threads).build() {
                Ok(pool) => pool.install(|| {
                    (0..props.block_count)
                        .into_par_iter()
                        .map(&load_layer)
                        .collect::<Result<Vec<_>>>()
                })?,
                Err(_) => (0..props.block_count)
                    .into_par_iter()
                    .map(&load_layer)
                    .collect::<Result<Vec<_>>>()?,
            }
        } else {
            let mut layers = Vec::with_capacity(props.block_count);
            for i in NiceProgressBar::<_, 'b'>(
                0..props.block_count,
                "Loading repeating layers",
                &new_multi_progress(),
            ) {
                layers.push(load_layer(i)?);
            }
            layers
        };
        let layers_ms = t_layers.elapsed().as_secs_f64() * 1000.0;
        tracing::info!(
            "zen7 safetensors load: embed+head={embed_ms:.0}ms layers({block_count}, parallel={allow_parallel})={layers_ms:.0}ms",
            block_count = props.block_count,
        );
        let Some(ngram) = layers[ngram_layer].ngram.as_ref() else {
            hanzo_ml::bail!("layer {ngram_layer} has no n-gram block");
        };
        let looped = match (&cfg.zen7_loop, limits.max) {
            (_, 1) => None,
            (None, max) => hanzo_ml::bail!(
                "ENGINE_ZEN7_MAX_PASSES={max} but the checkpoint has no zen7_loop block"
            ),
            (Some(_), max) if max > crate::models::zen7_loop::MAX_LOOP_PASSES => hanzo_ml::bail!(
                "ENGINE_ZEN7_MAX_PASSES={max} exceeds the maximum supported {} loop passes",
                crate::models::zen7_loop::MAX_LOOP_PASSES
            ),
            (Some(lc), _) if (lc.core_start..lc.core_end).contains(&ngram_layer) => {
                hanzo_ml::bail!("the loop span contains the n-gram layer {ngram_layer}")
            }
            (Some(lc), max) => {
                let dir = weights
                    .first()
                    .and_then(|w| w.parent())
                    .ok_or_else(|| hanzo_ml::Error::msg("no weights to find the loop beside"))?;
                let path = dir.join(&lc.weights_file);
                let shape = LoopShape {
                    streams,
                    hidden: text.hidden_size,
                    layers: props.block_count,
                    experts: text.num_experts,
                };
                let mixer = Zen7Loop::load(&path, lc, shape, &device)?.with_max_passes(max);
                tracing::info!(
                    "zen7 loop: {} passes held of {}, span {}..{}, weights {} sha256 {}",
                    max,
                    lc.num_passes,
                    lc.core_start,
                    lc.core_end,
                    path.display(),
                    mixer.sha256()
                );
                Some(Looped {
                    mixer,
                    unroll: Unroll::new(props.block_count, lc.core_start, lc.core_end, max)?,
                    limits,
                })
            }
        };
        let unroll = looped.as_ref().map(|l| l.unroll);
        let cache_layers = unroll.map_or(props.block_count, |u| u.total());
        let physical = |c: usize| match unroll {
            Some(u) if c >= u.layers => u.start + (c - u.layers) % u.width(),
            _ => c,
        };
        let attention_cache = |c: usize| attention(physical(c));
        let attention_layers: Vec<usize> = match unroll {
            Some(u) => u.expand(&attention),
            None => (0..props.block_count).filter(|&i| attention(i)).collect(),
        };
        let cache = hybrid_cache(
            &props,
            cache_layers,
            &attention_cache,
            ngram,
            attention_layers.len(),
            dtype,
            &device,
        )?;
        let zen8_ttt_overlay = load_zen8_ttt_overlay_if_active(
            &layers,
            text.hidden_size,
            &device,
        )?;
        Ok(Self {
            tok_embeddings: TokenEmbedding::dense(tok_embeddings, text.hidden_size),
            streams,
            ngram_layer,
            layers,
            head,
            output,
            rotary,
            qsa: Some(text.qsa()?),
            device,
            cache,
            max_seq_len: props.max_seq_len,
            indexer_budget: text.indexer_budget,
            mapper: Some(mapper),
            dtype,
            mtp: Default::default(),
            spec_capture: crate::speculative::HiddenPrefixCapture::default(),
            taps: std::sync::Mutex::new(None),
            capture_layer_mids: std::sync::Mutex::new(None),
            transient_delta_override: std::sync::Mutex::new(None),
            ckpt: std::sync::Mutex::new(None),
            looped,
            cache_layers,
            meta: Some({
                let kv = crate::paged_attention::KvLayers::indexed(
                    crate::paged_attention::ModelConfigMetadata {
                        max_seq_len: props.max_seq_len,
                        num_layers: cache_layers,
                        hidden_size: text.hidden_size,
                        num_kv_heads: props.head_count_kv,
                        num_attn_heads: props.head_count,
                        sliding_window: None,
                        k_head_dim: props.head_dim,
                        v_head_dim: props.head_dim,
                        kv_cache_layout: crate::paged_attention::KvCacheLayout::Standard,
                    },
                    &attention_layers,
                    crate::paged_attention::IndexEntries {
                        num_layers: cache_layers,
                        width: text.indexer_head_dim,
                    },
                );
                match unroll {
                    Some(u) => kv.with_loop_span(props.block_count, u.width()),
                    None => kv,
                }
            }),
            gguf_props: None,
            switch_adapters: None,
            compressed_deltas: None,
            base_dir: weights
                .first()
                .and_then(|p| p.parent())
                .map(std::path::Path::to_path_buf),
            base_sha256: None,
            default_adapter_sku: None,
            default_delta_sku: None,
            personalization_gen: std::sync::atomic::AtomicU64::new(0),
            zen8_ttt_overlay: std::sync::Mutex::new(zen8_ttt_overlay),
        })
    }
}

impl ModelConfig::FromGGUF for ModelWeights {
    fn from_gguf<R: std::io::Seek + std::io::Read>(
        mut ct: Content<'_, R>,
        device: &Device,
        mapper: Box<dyn DeviceMapper + Send + Sync>,
        attention_mechanism: AttentionImplementation,
        dtype: DType,
    ) -> Result<Self> {
        let meta = ct.get_metadata();
        verify_arch(meta, &[ARCH])?;
        let md = ContentMetadata {
            path_prefix: ARCH,
            metadata: meta,
        };
        let get = |key: &str| {
            md.get_value::<u32>(key)
                .map(|v| v as usize)
                .map_err(|e| hanzo_ml::Error::Msg(format!("{e}")))
        };
        let mut props = PropsGGUF::try_from(&md, true)?;
        let streams = get("hyper_connection.count")?;
        // Keys the indexer keeps per query. Past them QSA selects, so they no longer cap the context.
        let indexer_budget = get("attention.indexer.top_k")?;
        let yarn = yarn(&md, props.max_seq_len)?;
        if let Some(yarn) = yarn {
            props.max_seq_len = yarn.context();
        }
        let indexers = (0..props.block_count)
            .map(|i| qsa::Config::from_gguf(&md, i))
            .collect::<Result<Vec<_>>>()?;
        // An INT32 array in the file, as the converter writes Python ints.
        let ngram_layer = match md.get_value::<Vec<i32>>("ple.layers") {
            Ok(layers) if layers.len() == 1 && layers[0] >= 0 => layers[0] as usize,
            other => hanzo_ml::bail!("zen6 needs exactly one n-gram layer, got {other:?}"),
        };
        let hash = Hash::from_gguf(&md)?;
        let eps = props.rms_norm_eps;

        let attention = |i: usize| (i + 1) % props.full_attention_interval == 0;

        let t_load_start = std::time::Instant::now();
        let tok_embeddings = TokenEmbedding::quant(ct.tensor("token_embd.weight", device)?)?;
        let output: Arc<dyn QuantMethod> = if ct.has_tensor("output_hot.weight")
            && ct.has_tensor("output_cold.weight")
            && ct.has_tensor("output_hot.indices")
        {
            let hot_qt = ct.tensor("output_hot.weight", device)?;
            let cold_qt = ct.tensor("output_cold.weight", device)?;
            let hot_ids = ct
                .tensor("output_hot.indices", &Device::Cpu)?
                .dequantize(&Device::Cpu)?
                .to_dtype(DType::U32)?
                .flatten_all()?
                .to_vec1::<u32>()?;
            let (hot_rows, _) = hot_qt.shape().dims2()?;
            let (cold_rows, _) = cold_qt.shape().dims2()?;
            let total_vocab = hot_rows + cold_rows;
            let mut is_hot = vec![false; total_vocab];
            for &id in &hot_ids {
                if (id as usize) < total_vocab {
                    is_hot[id as usize] = true;
                }
            }
            let cold_ids: Vec<u32> = (0..total_vocab as u32)
                .filter(|&id| !is_hot[id as usize])
                .collect();
            Arc::new(crate::models::vocab_head::FrequencyBucketedHead::from_quantized_buckets(
                hot_qt, cold_qt, hot_ids, cold_ids, device,
            )?)
        } else {
            let output_qt = ct.tensor("output.weight", device)?;
            let (output_out, output_in) = output_qt.shape().dims2()?;
            let hot_vocab_env = std::env::var("HANZO_LM_HEAD_HOT_VOCAB")
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
                .filter(|&n| n > 0 && n < output_out);
            let qmm: Arc<dyn QuantMethod> = if let Some(hot_n) = hot_vocab_env {
                Arc::new(
                    crate::models::vocab_head::FrequencyBucketedHead::from_qtensor_hot_prefix(
                        &output_qt,
                        hot_n,
                        hanzo_ml::quantized::GgmlDType::PQ2_0,
                        device,
                    )?,
                )
            } else {
                gguf_qmm(output_qt)?
            };
            if hanzo_quant::projection::training() {
                hanzo_quant::projection::wrap("lm_head", output_in, output_out, qmm)
            } else {
                qmm
            }
        };
        let head = Mixer::from_gguf(&mut ct, "output_hc", streams, eps, device)?;
        let embed_ms = t_load_start.elapsed().as_secs_f64() * 1000.0;

        let t_ple = std::time::Instant::now();
        let ngram_dev = mapper.device_for(ngram_layer, false).unwrap_or(device);
        let mut ngram = Some(Ngram::load(
            &mut ct,
            hash,
            ngram_layer,
            f64::from(eps),
            ngram_dev,
        )?);
        let ple_ms = t_ple.elapsed().as_secs_f64() * 1000.0;

        let rotary = Arc::new(Qwen3VLRotaryEmbedding::new_yarn(
            props.rope_freq_base,
            props.rot_dim,
            device,
            props.mrope_section.clone(),
            yarn,
        )?);
        let mut shape = None;

        let t_layers = std::time::Instant::now();
        let mut layers = Vec::with_capacity(props.block_count);
        for i in NiceProgressBar::<_, 'b'>(
            0..props.block_count,
            "Loading repeating layers",
            &new_multi_progress(),
        ) {
            let prefix = format!("blk.{i}");
            let dev = mapper.device_for(i, false).unwrap_or(device);
            let rotary = if dev.same_device(device) {
                rotary.clone()
            } else {
                Arc::new(Qwen3VLRotaryEmbedding::new_yarn(
                    props.rope_freq_base,
                    props.rot_dim,
                    dev,
                    props.mrope_section.clone(),
                    yarn,
                )?)
            };
            let index = match indexers[i] {
                Some(cfg) if attention(i) => {
                    if shape.is_some_and(|s| s != cfg) {
                        hanzo_ml::bail!("zen6 layer {i}: an indexer unlike the others");
                    }
                    shape = Some(cfg);
                    Some(qsa::Indexer::from_gguf(&mut ct, &prefix, cfg, eps, dev)?)
                }
                None if !attention(i) => None,
                _ => hanzo_ml::bail!("zen6 layer {i}: indexer and attention schedule disagree"),
            };
            let mix = if attention(i) {
                let paged = match attention_mechanism {
                    AttentionImplementation::PagedAttention => {
                        Some(PagedAttention::new(props.head_dim, dev, None)?)
                    }
                    AttentionImplementation::Eager => None,
                };
                LayerImpl::FullAttention(
                    GatedFullAttention::load(&mut ct, &prefix, &props, rotary, paged, dev, dtype)?
                        .qsa(),
                )
            } else {
                // The output gate is a sigmoid here, where Qwen3.5 uses silu.
                LayerImpl::LinearAttention(
                    QGatedDeltaNet::load(&mut ct, &prefix, &props, dev)?.sigmoid(),
                )
            };
            layers.push(Layer {
                phys_layer: i,
                mix,
                index,
                attn: Branch::from_gguf(&mut ct, &format!("{prefix}.hc_attn"), streams, eps, dev)?,
                ffn: Branch::from_gguf(&mut ct, &format!("{prefix}.hc_ffn"), streams, eps, dev)?,
                moe: FusedMoe::from_gguf(&mut ct, &prefix, dev, props.num_experts_per_tok)?,
                ngram: if i == ngram_layer { ngram.take() } else { None },
            });
        }
        let layers_ms = t_layers.elapsed().as_secs_f64() * 1000.0;

        let Some(ngram) = layers[ngram_layer].ngram.as_ref() else {
            hanzo_ml::bail!("layer {ngram_layer} has no n-gram block");
        };
        let qsa = shape.ok_or_else(|| hanzo_ml::Error::msg("zen6 without attention"))?;
        let attention_layers = layers.iter().filter(|l| l.index.is_some()).count();
        let t_kv = std::time::Instant::now();
        let cache = hybrid_cache(
            &props,
            props.block_count,
            &attention,
            ngram,
            attention_layers,
            dtype,
            device,
        )?;
        let kv_ms = t_kv.elapsed().as_secs_f64() * 1000.0;
        let total_ms = t_load_start.elapsed().as_secs_f64() * 1000.0;
        tracing::info!(
            "zen6 startup_prof: layers={} embed_ms={:.1} ple_ms={:.1} layers_ms={:.1} kv_ms={:.1} total_ms={:.1}",
            props.block_count,
            embed_ms,
            ple_ms,
            layers_ms,
            kv_ms,
            total_ms,
        );

        let zen8_ttt_overlay = load_zen8_ttt_overlay_if_active(
            &layers,
            props.embedding_length,
            device,
        )?;
        Ok(Self {
            tok_embeddings,
            streams,
            ngram_layer,
            layers,
            head,
            output,
            rotary,
            qsa: Some(qsa),
            device: device.clone(),
            cache,
            max_seq_len: props.max_seq_len,
            indexer_budget,
            mapper: Some(mapper),
            dtype,
            mtp: Default::default(),
            spec_capture: crate::speculative::HiddenPrefixCapture::default(),
            taps: std::sync::Mutex::new(None),
            capture_layer_mids: std::sync::Mutex::new(None),
            transient_delta_override: std::sync::Mutex::new(None),
            ckpt: std::sync::Mutex::new(None),
            looped: None,
            cache_layers: props.block_count,
            meta: None,
            gguf_props: Some(props),
            switch_adapters: None,
            compressed_deltas: None,
            base_dir: None,
            base_sha256: None,
            default_adapter_sku: None,
            default_delta_sku: None,
            personalization_gen: std::sync::atomic::AtomicU64::new(0),
            zen8_ttt_overlay: std::sync::Mutex::new(zen8_ttt_overlay),
        })
    }
}

fn load_zen8_ttt_overlay_if_active(
    layers: &[Layer],
    hidden_size: usize,
    device: &Device,
) -> Result<Option<Arc<crate::kv_cache::Zen8TttOverlay>>> {
    let Some(cfg) = crate::kv_cache::Zen8TttConfig::global() else {
        return Ok(None);
    };
    let overlay = build_zen8_ttt_overlay(layers, hidden_size, &cfg, device)?;
    Ok(Some(Arc::new(overlay)))
}

fn build_zen8_ttt_overlay(
    layers: &[Layer],
    hidden_size: usize,
    cfg: &crate::kv_cache::Zen8TttConfig,
    device: &Device,
) -> Result<crate::kv_cache::Zen8TttOverlay> {
    if let Some(ref path) = cfg.overlay_path {
        let ov = crate::kv_cache::Zen8TttOverlay::from_safetensors(path, device)?;
        tracing::info!(
            path = %path.display(),
            schema = %ov.schema,
            layers = ?ov.layer_ids(),
            params = ov.total_params(),
            "Loaded Zen 8 TTT-MLP sidecar overlay"
        );
        Ok(ov)
    } else {
        let qsa_layer_ids: Vec<usize> = layers
            .iter()
            .filter(|l| l.index.is_some())
            .map(|l| l.phys_layer)
            .collect();
        let ov = crate::kv_cache::Zen8TttOverlay::new_orthogonal_for_layers(
            &qsa_layer_ids,
            hidden_size,
            cfg,
            device,
        )?;
        tracing::info!(
            layers = ?qsa_layer_ids,
            mem_ff_dim = cfg.mem_ff_dim,
            kai_tau_gen = cfg.kai_tau_gen,
            "Initialized zero-overlay orthogonal Zen 8 TTT-MLP (Step-0 gamma_ttt = 0.0)"
        );
        Ok(ov)
    }
}

/// YaRN from the GGUF `rope.scaling.{type, factor, original_context_length, yarn_beta_fast,
/// yarn_beta_slow}`, `None` when the file declares no scaling. The original length defaults to
/// `context`; [`Yarn::mrope`] counts the ramp over four times the original length, the M-RoPE
/// table's.
fn yarn(md: &ContentMetadata, context: usize) -> Result<Option<Yarn>> {
    let msg = |e: anyhow::Error| hanzo_ml::Error::Msg(e.to_string());
    match md
        .get_option_value::<String>("rope.scaling.type")
        .map_err(msg)?
        .as_deref()
    {
        None | Some("none") => Ok(None),
        Some("yarn") => {
            let original = md
                .get_option_value::<u32>("rope.scaling.original_context_length")
                .map_err(msg)?
                .map_or(context, |v| v as usize);
            let beta = |key: &str, default: f32| {
                md.get_option_value::<f32>(key)
                    .map(|v| f64::from(v.unwrap_or(default)))
                    .map_err(msg)
            };
            Yarn::mrope(
                f64::from(md.get_value::<f32>("rope.scaling.factor").map_err(msg)?),
                original,
                beta("rope.scaling.yarn_beta_fast", 32.0)?,
                beta("rope.scaling.yarn_beta_slow", 1.0)?,
            )
            .map(Some)
        }
        Some(other) => hanzo_ml::bail!("zen6 takes YaRN rope scaling, not `{other}`"),
    }
}

/// At trace level, a fingerprint of `t`: its sum and absolute sum, and for its last token the
/// norm and a 64-value sketch (signed sums over a fixed pseudo-random ±1 pattern, scaled by
/// 1/√len). The sketch is linear, so two runs' sketches differ by the sketch of their difference,
/// whose norm estimates the difference's: runs on two backends line up stage by stage.
fn trace(stage: &str, layer: usize, t: &Tensor) -> Result<()> {
    const SKETCH: usize = 64;
    if tracing::enabled!(tracing::Level::TRACE) {
        let t = t.to_dtype(DType::F32)?.to_device(&Device::Cpu)?;
        let sum = t.sum_all()?.to_scalar::<f32>()?;
        let abs = t.abs()?.sum_all()?.to_scalar::<f32>()?;
        // The last token: position `seq - 1` of `[batch, seq, ..]`, or the last row of logits.
        let last = if t.rank() >= 3 {
            t.narrow(1, t.dim(1)? - 1, 1)?
        } else {
            t.narrow(0, t.dim(0)? - 1, 1)?
        };
        let v = last.flatten_all()?.to_vec1::<f32>()?;
        let norm = v.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
        let scale = (v.len() as f64).sqrt().recip();
        let sketch: Vec<f32> = (0..SKETCH as u64)
            .map(|j| {
                let dot: f64 = v
                    .iter()
                    .enumerate()
                    .map(|(i, x)| {
                        // splitmix64 of (i, j): one sign bit per entry.
                        let mut z = (i as u64).wrapping_mul(SKETCH as u64).wrapping_add(j);
                        z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
                        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                        if (z ^ (z >> 31)) & 1 == 0 {
                            f64::from(*x)
                        } else {
                            -f64::from(*x)
                        }
                    })
                    .sum();
                (dot * scale) as f32
            })
            .collect();
        tracing::trace!(
            "{stage} {layer}: sum {sum:.6e} abs {abs:.6e} norm {norm:.6e} sketch {sketch:?}"
        );
    }
    Ok(())
}

mod zen7_prof {
    use hanzo_ml::{Device, Result};
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
    use std::sync::OnceLock;
    use std::time::Instant;

    pub(super) static NGRAM_NS: AtomicU64 = AtomicU64::new(0);
    pub(super) static GDN_NS: AtomicU64 = AtomicU64::new(0);
    pub(super) static GDN_BRANCH_NS: AtomicU64 = AtomicU64::new(0);
    pub(super) static ATTN_NS: AtomicU64 = AtomicU64::new(0);
    pub(super) static ATTN_BRANCH_NS: AtomicU64 = AtomicU64::new(0);
    pub(super) static MOE_NS: AtomicU64 = AtomicU64::new(0);
    pub(super) static FFN_BRANCH_NS: AtomicU64 = AtomicU64::new(0);
    pub(super) static HEAD_NS: AtomicU64 = AtomicU64::new(0);
    pub(super) static TOTAL_NS: AtomicU64 = AtomicU64::new(0);
    pub(super) static STEPS: AtomicUsize = AtomicUsize::new(0);

    #[inline]
    pub(super) fn enabled() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| {
            std::env::var("HANZO_ZEN7_PROF")
                .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                .unwrap_or(false)
        })
    }

    #[inline]
    pub(super) fn begin(on: bool, dev: &Device) -> Result<Option<Instant>> {
        if !on {
            return Ok(None);
        }
        dev.synchronize()?;
        Ok(Some(Instant::now()))
    }

    #[inline]
    pub(super) fn end(t0: Option<Instant>, dev: &Device, acc: &AtomicU64) -> Result<()> {
        if let Some(t0) = t0 {
            dev.synchronize()?;
            acc.fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
        }
        Ok(())
    }

    pub(super) fn maybe_dump() {
        let s = STEPS.fetch_add(1, Relaxed) + 1;
        if s % 32 != 0 {
            return;
        }
        let n = 32.0 * 1e6;
        let ngram = NGRAM_NS.swap(0, Relaxed) as f64 / n;
        let gdn = GDN_NS.swap(0, Relaxed) as f64 / n;
        let gdn_b = GDN_BRANCH_NS.swap(0, Relaxed) as f64 / n;
        let attn = ATTN_NS.swap(0, Relaxed) as f64 / n;
        let attn_b = ATTN_BRANCH_NS.swap(0, Relaxed) as f64 / n;
        let moe = MOE_NS.swap(0, Relaxed) as f64 / n;
        let ffn_b = FFN_BRANCH_NS.swap(0, Relaxed) as f64 / n;
        let head = HEAD_NS.swap(0, Relaxed) as f64 / n;
        let total = TOTAL_NS.swap(0, Relaxed) as f64 / n;
        let hc = (gdn_b - gdn).max(0.0) + (attn_b - attn).max(0.0) + (ffn_b - moe).max(0.0);
        let other = (total - ngram - gdn - attn - moe - hc - head).max(0.0);
        eprintln!(
            "[ZEN7_PROF step={s} avg/tok] total={total:.2}ms ({:.1} t/s) | moe={moe:.2}ms gdn={gdn:.2}ms attn={attn:.2}ms hc={hc:.2}ms head={head:.2}ms ngram={ngram:.2}ms other={other:.2}ms",
            if total > 0.0 { 1000.0 / total } else { 0.0 }
        );
    }
}

impl ModelWeights {
    #[allow(dead_code)]
    pub fn has_qsa(&self) -> bool {
        self.qsa.is_some()
    }

    #[allow(dead_code)]
    pub fn qsa_budget(&self) -> usize {
        self.indexer_budget
    }

    /// The `canonical_base_sha256` of the checkpoint as measured at load; lineage checks use it
    /// in place of a scan of the base directory.
    pub fn set_base_sha256(&mut self, sha: String) {
        self.base_sha256 = Some(sha);
    }

    pub fn set_base_dir(&mut self, dir: std::path::PathBuf) {
        self.base_dir = Some(dir);
    }

    /// Attach or replace the loaded Zen 8 Eviction-to-TTT-MLP sidecar overlay.
    pub fn attach_zen8_ttt_overlay(&self, overlay: Arc<crate::kv_cache::Zen8TttOverlay>) {
        if let Ok(mut guard) = self.zen8_ttt_overlay.lock() {
            *guard = Some(overlay);
        }
    }

    fn resolve_zen8_ttt_overlay(
        &self,
        cfg: &crate::kv_cache::Zen8TttConfig,
    ) -> Result<Arc<crate::kv_cache::Zen8TttOverlay>> {
        let mut guard = self
            .zen8_ttt_overlay
            .lock()
            .map_err(|_| hanzo_ml::Error::msg("zen8_ttt_overlay mutex poisoned"))?;
        if let Some(ref existing) = *guard {
            if cfg.overlay_path.is_none() || existing.source_path == cfg.overlay_path {
                return Ok(Arc::clone(existing));
            }
        }
        let hidden_size = self.tok_embeddings.hidden_size();
        let overlay = Arc::new(build_zen8_ttt_overlay(
            &self.layers,
            hidden_size,
            cfg,
            &self.device,
        )?);
        *guard = Some(Arc::clone(&overlay));
        Ok(overlay)
    }

    /// Registers a per-expert SwitchLinear MoE LoRA adapter (e.g. `zen7-coder`, `zen7-cyber`) in
    /// the model's canonical [`crate::models::zen7_adapters::LazyAdapterPool`].
    ///
    /// Enforces fail-closed `parent_base_sha256` verification whenever the adapter carries
    /// `parent_base_sha256` or the base checkpoint carries `zen_release_manifest.json`.
    pub fn register_switch_linear_adapter(
        &mut self,
        spec: crate::models::zen7_adapters::SwitchLinearAdapterSpec,
    ) -> anyhow::Result<()> {
        use crate::models::zen7_adapters::{LazyAdapterPool, SwitchLinearAdapterRegistry};

        let enforce_lineage = spec.parent_base_sha256.is_some()
            || self
                .base_dir
                .as_ref()
                .is_some_and(|d| d.join("zen_release_manifest.json").is_file());

        if self.switch_adapters.is_none() {
            let max_bytes = std::env::var("HANZO_ADAPTER_POOL_MIB")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .map(|mib| mib.saturating_mul(1024 * 1024))
                .unwrap_or(8 * 1024 * 1024 * 1024);
            let registry = if enforce_lineage {
                let dir = self.base_dir.as_deref().ok_or_else(|| {
                    anyhow::anyhow!(
                        "SwitchLinear adapter '{}' requires lineage verification but base_dir is unset",
                        spec.sku
                    )
                })?;
                match &self.base_sha256 {
                    Some(sha) => SwitchLinearAdapterRegistry::from_base(dir, sha.clone())?,
                    None => SwitchLinearAdapterRegistry::from_base_dir(dir)?,
                }
            } else {
                tracing::warn!(
                    sku = %spec.sku,
                    path = %spec.safetensors_path.display(),
                    "Registering unstamped SwitchLinear adapter without zen_release_manifest.json / parent_base_sha256"
                );
                SwitchLinearAdapterRegistry::new().with_allow_unverified(true)
            };
            self.switch_adapters = Some(Arc::new(LazyAdapterPool::new(registry, max_bytes)));
        }

        let pool = self.switch_adapters.as_ref().expect("initialized above");
        pool.register_verified(spec)?;
        self.personalization_gen
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        Ok(())
    }

    pub fn set_default_switch_linear_adapter(&mut self, sku: String) {
        self.default_adapter_sku = Some(sku);
        self.personalization_gen
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
    }

    pub fn clear_default_switch_linear_adapter(&mut self) {
        self.default_adapter_sku = None;
        self.personalization_gen
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
    }

    pub fn has_switch_linear_adapter(&self, sku: &str) -> bool {
        self.switch_adapters
            .as_ref()
            .is_some_and(|pool| pool.has_adapter(sku))
    }

    pub fn has_default_switch_linear_adapter(&self) -> bool {
        self.default_adapter_sku.is_some()
    }

    /// Registers a compact dense behavioral / null-space residual bundle
    /// ([`hanzo_quant::CompressedDeltaBundle`]) under `spec.sku` with fail-closed lineage
    /// enforcement when `parent_base_sha256` or `zen_release_manifest.json` is present.
    pub fn register_compressed_delta_bundle(
        &mut self,
        spec: crate::models::zen7_adapters::CompressedDeltaSpec,
    ) -> anyhow::Result<()> {
        use crate::models::zen7_adapters::{compute_canonical_base_sha256, CompressedDeltaPool};

        let enforce_lineage = spec.parent_base_sha256.is_some()
            || self
                .base_dir
                .as_ref()
                .is_some_and(|d| d.join("zen_release_manifest.json").is_file());

        if self.compressed_deltas.is_none() {
            let max_bytes = std::env::var("HANZO_DELTA_POOL_MIB")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .map(|mib| mib.saturating_mul(1024 * 1024))
                .unwrap_or(2 * 1024 * 1024 * 1024);
            let pool = if enforce_lineage {
                let dir = self.base_dir.as_deref().ok_or_else(|| {
                    anyhow::anyhow!(
                        "CompressedDeltaBundle '{}' requires lineage verification but base_dir is unset",
                        spec.sku
                    )
                })?;
                let base_sha = match &self.base_sha256 {
                    Some(sha) => sha.clone(),
                    None => compute_canonical_base_sha256(dir)?,
                };
                CompressedDeltaPool::new(Some(base_sha), false, max_bytes)
            } else {
                tracing::warn!(
                    sku = %spec.sku,
                    path = %spec.safetensors_path.display(),
                    "Registering unstamped CompressedDeltaBundle without zen_release_manifest.json / parent_base_sha256"
                );
                CompressedDeltaPool::new(None, true, max_bytes)
            };
            self.compressed_deltas = Some(Arc::new(pool));
        }

        let pool = self.compressed_deltas.as_ref().expect("initialized above");
        pool.register_verified(spec)?;
        self.personalization_gen
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        Ok(())
    }

    /// Mounts an already-loaded [`hanzo_quant::CompressedDeltaBundle`] directly in memory under
    /// `sku` (for zero-copy programmatic / runtime mounting). Returns its `content_sha256`.
    pub fn mount_compressed_delta_bundle(
        &mut self,
        sku: impl Into<String>,
        bundle: Arc<hanzo_quant::CompressedDeltaBundle>,
    ) -> String {
        use crate::models::zen7_adapters::CompressedDeltaPool;
        let sku = sku.into();
        let pool = self.compressed_deltas.get_or_insert_with(|| {
            Arc::new(CompressedDeltaPool::new(None, true, 2 * 1024 * 1024 * 1024))
        });
        let digest = pool.mount_in_memory(&sku, bundle, None);
        self.personalization_gen
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        digest
    }

    /// Unmounts a compressed delta bundle for `sku`, restoring exact zero-delta base execution
    /// (and clearing `default_delta_sku` if it matched `sku`).
    pub fn unmount_compressed_delta_bundle(&mut self, sku: &str) -> bool {
        if self.default_delta_sku.as_deref().is_some_and(|d| {
            crate::models::zen7_adapters::normalize_adapter_sku(d)
                == crate::models::zen7_adapters::normalize_adapter_sku(sku)
        }) {
            self.default_delta_sku = None;
        }
        let removed = self
            .compressed_deltas
            .as_ref()
            .is_some_and(|pool| pool.unmount(sku));
        self.personalization_gen
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        removed
    }

    pub fn set_default_compressed_delta_bundle(&mut self, sku: Option<String>) {
        self.default_delta_sku = sku;
        self.personalization_gen
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
    }

    /// Sets an ordered stack of default `CompressedDeltaBundle` SKUs (encoded as `+`-delimited).
    pub fn set_default_compressed_delta_stack(&mut self, skus: &[&str]) {
        self.default_delta_sku = if skus.is_empty() {
            None
        } else {
            Some(skus.join("+"))
        };
        self.personalization_gen
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
    }

    pub fn personalization_generation(&self) -> u64 {
        self.personalization_gen
            .load(std::sync::atomic::Ordering::Acquire)
    }

    /// Pins every device-resident SwitchLinear adapter and CompressedDeltaBundle active across
    /// all batch rows in `adapter_skus` (falling back to model defaults) so single-sequence AND
    /// batched (`c=2..4`) CUDA/ROCm decode graphs can safely capture and replay personalized
    /// inference with zero dangling pointers and strict per-row isolation.
    pub(crate) fn pin_decode_personalization(
        &self,
        adapter_skus: &[Option<String>],
    ) -> Result<crate::models::zen7_adapters::Zen7PersonalizationPin> {
        use crate::models::zen7_adapters::{parse_delta_stack_skus, Zen7PersonalizationPin};
        use std::hash::{Hash, Hasher};
        let gen = self.personalization_generation();
        let rows = adapter_skus.len().max(1);
        let mut adapter_pins = Vec::new();
        let mut delta_pins = Vec::new();
        let mut row_hasher = std::collections::hash_map::DefaultHasher::new();
        rows.hash(&mut row_hasher);

        for row in 0..rows {
            row.hash(&mut row_hasher);
            let req_sku = adapter_skus.get(row).and_then(|s| s.as_deref());
            if let Some(pool) = self.switch_adapters.as_ref() {
                let mut found = None;
                let candidates: Vec<&str> = match req_sku {
                    Some(s) => parse_delta_stack_skus(s),
                    None => self.default_adapter_sku.as_deref().into_iter().collect(),
                };
                for cand in candidates {
                    if let Some(pin) = pool.acquire(cand, &self.device, self.dtype)? {
                        found = Some(pin);
                        break;
                    }
                }
                if found.is_none() {
                    if let Some(def) = self.default_adapter_sku.as_deref() {
                        found = pool.acquire(def, &self.device, self.dtype)?;
                    }
                }
                if let Some(pin) = found {
                    pin.adapter().spec.sku.hash(&mut row_hasher);
                    adapter_pins.push(pin);
                } else {
                    0u8.hash(&mut row_hasher);
                }
            }
            if let Some(pool) = self.compressed_deltas.as_ref() {
                let delta_src = req_sku.or(self.default_delta_sku.as_deref());
                if let Some(src) = delta_src {
                    for cand in parse_delta_stack_skus(src) {
                        if let Some(pin) = pool.acquire(cand, &self.device)? {
                            pin.sku().hash(&mut row_hasher);
                            delta_pins.push(pin);
                        }
                    }
                } else {
                    0u8.hash(&mut row_hasher);
                }
            }
        }

        Ok(Zen7PersonalizationPin::from_batch_pins(
            adapter_pins,
            delta_pins,
            row_hasher.finish(),
            gen,
        ))
    }

    pub fn has_compressed_delta_bundle(&self, sku: &str) -> bool {
        self.compressed_deltas
            .as_ref()
            .is_some_and(|pool| pool.has_bundle(sku))
    }

    pub fn has_default_compressed_delta_bundle(&self) -> bool {
        self.default_delta_sku.is_some()
    }

    /// Returns the domain-separated cryptographic cache-salt tag (`delta_bundle:<sha256>`) for the
    /// active compressed delta bundle resolved for `sku` (falling back to `default_delta_sku`), or
    /// `None` when no compressed delta bundle applies.
    pub fn compressed_delta_cache_tag(&self, sku: Option<&str>) -> Option<String> {
        let resolved = sku.or(self.default_delta_sku.as_deref())?;
        let pool = self.compressed_deltas.as_ref()?;
        let parts = crate::models::zen7_adapters::parse_delta_stack_skus(resolved);
        if parts.len() <= 1 {
            return pool.cache_salt_tag(resolved);
        }
        let tags: Vec<String> = parts
            .into_iter()
            .filter_map(|p| pool.cache_salt_tag(p))
            .collect();
        if tags.is_empty() {
            None
        } else {
            Some(format!("delta_stack:{}", tags.join("+")))
        }
    }

    pub fn compressed_delta_resident_bytes(&self) -> usize {
        self.compressed_deltas
            .as_ref()
            .map_or(0, |pool| pool.resident_bytes())
    }

    /// Pass-count limits of the attached loop, or `None` when running single-pass.
    pub(crate) fn recurrence_limits(&self) -> Option<Limits> {
        self.looped.as_ref().map(|l| l.limits)
    }

    /// Number of trained passes in the attached loop checkpoint (e.g. 3), or `None` if unlooped.
    pub(crate) fn recurrence_trained_passes(&self) -> Option<usize> {
        self.looped.as_ref().map(|l| l.mixer.trained_passes())
    }

    /// Number of decoder layers inside the looped core span (`core_end - core_start`).
    pub(crate) fn recurrence_span_layers(&self) -> Option<usize> {
        self.looped.as_ref().map(|l| l.mixer.span_layers())
    }

    /// First cache layer index belonging to passes `>= keep_passes` (abandoned when adaptive/auto
    /// halting monotonically narrows a sequence's active depth), or `None` when unlooped or
    /// keeping all passes.
    pub(crate) fn recurrence_abandon_layer(&self, keep_passes: usize) -> Option<usize> {
        let u = self.looped.as_ref()?.unroll;
        (keep_passes > 0 && keep_passes < u.passes).then(|| u.cache(u.start, keep_passes))
    }

    /// Number of leading layer recurrent pools (excluding trailing side pools such as n-gram) that
    /// MUST hold populated state (`seqlen_offset == expected_len`) for a sequence running `passes`
    /// passes.
    pub(crate) fn recurrence_required_recurrent_pools(&self, passes: usize) -> Option<usize> {
        let u = self.looped.as_ref()?.unroll;
        let active_end = if passes > 0 && passes < u.passes {
            u.cache(u.start, passes)
        } else {
            u.total()
        };
        let physical = |c: usize| {
            if c >= u.layers {
                u.start + (c - u.layers) % u.width()
            } else {
                c
            }
        };
        Some(
            (0..active_end)
                .filter(|&c| matches!(self.layers[physical(c)].mix, LayerImpl::LinearAttention(_)))
                .count(),
        )
    }

    /// Advertises native request-scoped latent-editing capabilities (`hanzoai/engine#311`).
    pub fn latent_edit_capabilities(&self) -> crate::latent_edit::LatentEditCapabilities {
        let num_layers = self.layers.len();
        let hidden_size = self.tok_embeddings.hidden_size();
        let coordinate_revision = format!(
            "zen6:layers={num_layers}:hidden={hidden_size}:streams={}",
            self.streams
        );
        crate::latent_edit::LatentEditCapabilities::native_model(
            "zen6",
            &self.device,
            num_layers,
            hidden_size,
            coordinate_revision,
        )
    }

    /// Expanded paged-attention metadata when a loop sidecar is attached (or safetensors load).
    pub(crate) fn paged_meta(
        &self,
    ) -> Option<&crate::paged_attention::KvLayers<crate::paged_attention::ModelConfigMetadata>>
    {
        self.meta.as_ref()
    }

    /// Expand per-decoder-layer device placement across any extra loop pass cache banks.
    pub(crate) fn expand_layer_devices(&self, base: &[Option<Device>]) -> Vec<Option<Device>> {
        let Some(u) = self.looped.as_ref().map(|l| l.unroll) else {
            return base.to_vec();
        };
        let mut out = base.to_vec();
        for c in u.layers..u.total() {
            let phys = u.start + (c - u.layers) % u.width();
            out.push(base.get(phys).cloned().flatten());
        }
        out
    }

    /// SHA-256 hex digest of the attached Zen 7 loop weights, or `None` when single-pass.
    pub fn loop_sha256(&self) -> Option<&str> {
        self.looped.as_ref().map(|l| l.mixer.sha256())
    }

    /// Core recurrent layer span `(core_start, core_end)` when loop weights are attached.
    pub fn loop_span(&self) -> Option<(usize, usize)> {
        self.looped.as_ref().map(|l| l.mixer.span())
    }

    /// Active recurrence pass limits when loop weights are attached.
    pub fn loop_limits(&self) -> Option<Limits> {
        self.looped.as_ref().map(|l| l.limits)
    }

    /// Discover and attach a sibling `zen7_loop_weights.safetensors` sidecar from `dir` using the
    /// active server/env pass limits (`pass_limits()`).
    ///
    /// Returns `Ok(false)` when single-pass (`limits.max <= 1`, zero overhead), `Ok(true)` when a
    /// loop sidecar is loaded and its per-pass KV/QSA/GDN banks are wired, or `Err` when multi-pass
    /// was requested without a valid sidecar.
    pub fn attach_loop_from_dir(&mut self, dir: &std::path::Path) -> Result<bool> {
        let has_sidecar = self
            .gguf_loop_shape()
            .ok()
            .and_then(|shape| {
                crate::models::zen7_loop::discover_in_dir(dir, &shape)
                    .ok()
                    .flatten()
            })
            .is_some_and(|lc| dir.join(&lc.weights_file).is_file());
        let limits = resolve_pass_limits(has_sidecar)?;
        self.attach_loop_from_dir_with_limits(dir, limits)
    }

    /// [`Self::attach_loop_from_dir`] with explicit `limits`.
    pub fn attach_loop_from_dir_with_limits(
        &mut self,
        dir: &std::path::Path,
        limits: Limits,
    ) -> Result<bool> {
        if limits.max <= 1 {
            return Ok(false);
        }
        let shape = self.gguf_loop_shape()?;
        let Some(lc) = crate::models::zen7_loop::discover_in_dir(dir, &shape)? else {
            hanzo_ml::bail!(
                "ENGINE_ZEN7_MAX_PASSES={} but no zen7_loop config found in {}",
                limits.max,
                dir.display()
            );
        };
        let path = dir.join(&lc.weights_file);
        self.attach_loop_with_config(&path, &lc, shape, limits)
    }

    /// Attach an explicit Zen 7 loop weights `.safetensors` file (or a directory containing one)
    /// onto a GGUF-loaded model with explicit [`Limits`].
    ///
    /// Preserves single-slot eager cache state if a single slot was already initialized (for
    /// example after [`crate::load_zen7_gguf_for_compile`]).
    pub fn attach_loop_from_file(
        &mut self,
        weights_path: &std::path::Path,
        limits: Limits,
    ) -> Result<bool> {
        if weights_path.is_dir() {
            return self.attach_loop_from_dir_with_limits(weights_path, limits);
        }
        if limits.max <= 1 {
            return Ok(false);
        }
        let shape = self.gguf_loop_shape()?;
        let Some(lc) = crate::models::zen7_loop::discover_for_weights_file(weights_path, &shape)?
        else {
            hanzo_ml::bail!(
                "ENGINE_ZEN7_MAX_PASSES={} but no zen7_loop config found for {}",
                limits.max,
                weights_path.display()
            );
        };
        self.attach_loop_with_config(weights_path, &lc, shape, limits)
    }

    fn gguf_loop_shape(&self) -> Result<LoopShape> {
        let Some(props) = self.gguf_props.as_ref() else {
            hanzo_ml::bail!("attach_loop_from_dir is only for GGUF-loaded Zen 7 models");
        };
        let experts = props.num_experts.ok_or_else(|| {
            hanzo_ml::Error::msg("zen7 loop requires an MoE model with expert_count")
        })?;
        Ok(LoopShape {
            streams: self.streams,
            hidden: props.embedding_length,
            layers: props.block_count,
            experts,
        })
    }

    fn attach_loop_with_config(
        &mut self,
        path: &std::path::Path,
        lc: &crate::models::zen7_loop::LoopConfig,
        shape: LoopShape,
        limits: Limits,
    ) -> Result<bool> {
        let Some(props) = self.gguf_props.as_ref() else {
            hanzo_ml::bail!("attach_loop_from_dir is only for GGUF-loaded Zen 7 models");
        };
        if limits.default == 0 || limits.default > limits.max {
            hanzo_ml::bail!(
                "invalid zen7 loop limits: default={} exceeds max={}",
                limits.default,
                limits.max
            );
        }
        if limits.max > crate::models::zen7_loop::MAX_LOOP_PASSES {
            hanzo_ml::bail!(
                "ENGINE_ZEN7_MAX_PASSES={} exceeds the maximum supported {} loop passes",
                limits.max,
                crate::models::zen7_loop::MAX_LOOP_PASSES
            );
        }
        if (lc.core_start..lc.core_end).contains(&self.ngram_layer) {
            hanzo_ml::bail!(
                "the loop span contains the n-gram layer {}",
                self.ngram_layer
            );
        }
        let mixer = Zen7Loop::load(path, lc, shape, &self.device)?.with_max_passes(limits.max);
        let unroll = Unroll::new(props.block_count, lc.core_start, lc.core_end, limits.max)?;
        let cache_layers = unroll.total();
        let attention = |i: usize| matches!(self.layers[i].mix, LayerImpl::FullAttention(_));
        let physical = |c: usize| {
            if c >= unroll.layers {
                unroll.start + (c - unroll.layers) % unroll.width()
            } else {
                c
            }
        };
        let attention_cache = |c: usize| attention(physical(c));
        let attention_layers = unroll.expand(&attention);
        let Some(ngram) = self.layers[self.ngram_layer].ngram.as_ref() else {
            hanzo_ml::bail!("layer {} has no n-gram block", self.ngram_layer);
        };
        let had_single_slot = self
            .cache
            .hybrid()
            .state_indices_host()
            .is_some_and(|s| s.len() == 1);
        self.cache = hybrid_cache(
            props,
            cache_layers,
            &attention_cache,
            ngram,
            attention_layers.len(),
            self.dtype,
            &self.device,
        )?;
        self.cache_layers = cache_layers;
        if let Some(qsa) = self.qsa {
            self.meta = Some(
                crate::paged_attention::KvLayers::indexed(
                    crate::paged_attention::ModelConfigMetadata {
                        max_seq_len: props.max_seq_len,
                        num_layers: cache_layers,
                        hidden_size: props.embedding_length,
                        num_kv_heads: props.head_count_kv,
                        num_attn_heads: props.head_count,
                        sliding_window: None,
                        k_head_dim: props.head_dim,
                        v_head_dim: props.head_dim,
                        kv_cache_layout: crate::paged_attention::KvCacheLayout::Standard,
                    },
                    &attention_layers,
                    crate::paged_attention::IndexEntries {
                        num_layers: cache_layers,
                        width: qsa.dim(),
                    },
                )
                .with_loop_span(props.block_count, unroll.width()),
            );
        }
        tracing::info!(
            "zen7 loop (gguf): {} passes held of {}, span {}..{}, weights {} sha256 {}",
            limits.max,
            lc.num_passes,
            lc.core_start,
            lc.core_end,
            path.display(),
            mixer.sha256()
        );
        self.looped = Some(Looped {
            mixer,
            unroll,
            limits,
        });
        if had_single_slot {
            self.reset_single_slot_cache()?;
        }
        Ok(true)
    }

    /// Whether this single-token decode step can safely execute via a captured CUDA/ROCm decode
    /// graph. Requires:
    /// - non-empty `seqlen_offsets` with every offset > 0 (so GDN/PLE conv use the continuing
    ///   branch rather than baking the offset-0 zero-init path),
    /// - for `batch == 1`: covers 100% of steady-state decode steps when QSA is configured,
    ///   including group-closing boundaries and long-context sparse QSA (`offset + 1 > width`),
    /// - for `batch > 1` (CUDA): covers 100% of steady-state decode steps across ALL context
    ///   lengths (`1..262k+`), including dense batches, sparse batches, mixed dense+sparse
    ///   batches, arbitrary per-sequence group-closing phases, and slot permutations via
    ///   `DecodeGraphMode::{DenseBatched, SparseBatched}`, fused batched paged QSA sparse CUDA
    ///   kernels, and pool-indexed in-place GDN/PLE kernels.
    /// - for `batch > 1` (ROCm): covers 100% of dense-window decode steps (`all(offset + 1 <= width)`).
    /// - active `SwitchLinearAdapter`, `CompressedDeltaBundle`, and ordered `DeltaStack` weights
    ///   (pinned via `Zen7PersonalizationPin` and keyed by `(personalization_sig, personalization_gen)`).
    /// - no attached MTP head or contextual/low-rank memory overlay.
    #[allow(dead_code)]
    pub(crate) fn decode_graph_ineligible_reason(
        &self,
        seqlen_offsets: &[usize],
    ) -> Option<crate::models::zen7_telemetry::DecodeGraphFallbackReason> {
        use crate::models::zen7_telemetry::DecodeGraphFallbackReason;
        if seqlen_offsets.is_empty() {
            return Some(DecodeGraphFallbackReason::Other);
        }
        // Unlimited QSA Sliding Window performs dynamic cache compaction and inverse partial-RoPE
        // rotation inside eager `forward_sliding_with_deltas`, which is not graph-captureable.
        if self.qsa.is_some() && crate::kv_cache::QsaSlidingWindowConfig::global().is_some() {
            return Some(DecodeGraphFallbackReason::Other);
        }
        if seqlen_offsets.iter().any(|&o| o == 0) {
            return Some(DecodeGraphFallbackReason::OffsetZero);
        }
        if seqlen_offsets.len() > 1 {
            #[cfg(not(any(feature = "cuda", feature = "rocm")))]
            {
                return Some(DecodeGraphFallbackReason::BatchGtOne);
            }
            #[cfg(any(feature = "cuda", feature = "rocm"))]
            {
                #[cfg(feature = "cuda")]
                let is_cuda = self.device.is_cuda();
                #[cfg(not(feature = "cuda"))]
                let is_cuda = false;
                #[cfg(feature = "rocm")]
                let is_rocm = self.device.is_rocm();
                #[cfg(not(feature = "rocm"))]
                let is_rocm = false;
                if !is_cuda && !is_rocm {
                    return Some(DecodeGraphFallbackReason::BatchGtOne);
                }
                if is_rocm {
                    if let Some(cfg) = self.qsa {
                        if seqlen_offsets.iter().any(|&o| o + 1 > cfg.width()) {
                            return Some(DecodeGraphFallbackReason::BatchGtOne);
                        }
                    }
                }
            }
        }
        if self.mtp.lock().map_or(true, |slot| slot.is_some()) {
            return Some(DecodeGraphFallbackReason::MtpAttached);
        }
        // Contextual MoDE gates and per-token low-rank gain uploads perform host-side per-token
        // routing; stay eager for those until full device-side graph-capture kernels are qualified.
        // Constant row-only overlays remain capture-safe because `ngram_embed` is refreshed on host
        // into a stable buffer before `graph.launch()`.
        if let Some(overlay) = self.memory_overlay() {
            if overlay.is_active() {
                match overlay.snapshot() {
                    Ok(snap) if snap.has_contextual_gate => {
                        return Some(DecodeGraphFallbackReason::ContextualMemoryGate);
                    }
                    Ok(snap) if snap.has_value_proj_delta => {
                        return Some(DecodeGraphFallbackReason::ValueProjDelta);
                    }
                    Err(_) => return Some(DecodeGraphFallbackReason::Other),
                    _ => {}
                }
            }
        }
        None
    }

    #[allow(dead_code)]
    pub(crate) fn can_use_decode_graph(&self, seqlen_offsets: &[usize]) -> bool {
        self.decode_graph_ineligible_reason(seqlen_offsets)
            .is_none()
    }

    /// QSA indexer configuration shared by all attention layers (used to key and stage
    /// fixed-address QSA CUDA/ROCm decode-graph control buffers).
    #[allow(dead_code)]
    pub(crate) fn qsa_config(&self) -> Option<qsa::Config> {
        self.qsa
    }

    /// Active recurrent pool slot for single-sequence decode (`B == 1`), used to key captured
    /// decode graphs so a `B == 1` graph baked against one slot is never replayed on another.
    /// Returns `None` for batched decode (`B > 1`), where in-place pool-indexed kernels read
    /// slot IDs dynamically from a fixed-address GPU buffer so one graph serves any slot tuple.
    #[allow(dead_code)]
    pub(crate) fn active_recurrent_slot(&self) -> Option<usize> {
        let hybrid = self.cache.hybrid();
        match hybrid.state_indices_host()? {
            [slot] => Some(*slot as usize),
            _ => None,
        }
    }

    /// Active GPU recurrent pool slot indices `[B]` (`U32`) for batched (`B > 1`) decode graph
    /// staging. Returns `None` for `B == 1` (which uses constant-offset `PoolSlots::One`).
    #[allow(dead_code)]
    pub(crate) fn active_recurrent_state_indices(&self) -> Option<Tensor> {
        let hybrid = self.cache.hybrid();
        if hybrid.state_indices_host().is_some_and(|s| s.len() > 1) {
            hybrid.state_indices().cloned()
        } else {
            None
        }
    }

    /// Monotonic generation of the hybrid recurrent state pool buffers. Increments
    /// whenever `grow()` or `reset()` reallocates `conv_state`/`recurrent_state`,
    /// invalidating any captured CUDA/ROCm decode graph holding the old device pointers.
    #[allow(dead_code)]
    pub(crate) fn recurrent_pool_generation(&self) -> u64 {
        self.cache.hybrid().recurrent_pool_generation()
    }

    /// Advances host-tracked recurrent `seqlen_offset` metadata after a captured decode graph
    /// replay (`B == 1` or `B > 1`) so subsequent eager or batched steps see up-to-date offsets.
    ///
    /// Restricts advancement strictly to pools executed by `passes` (stock layers `0..base`,
    /// active span passes `1..passes`, and trailing side pools such as n-gram at `>= cache_layers`)
    /// so unrun higher-pass pools can never falsely advance.
    #[allow(dead_code)]
    pub(crate) fn advance_hybrid_seqlen_offset(&self, seqlen_offsets: &[usize], passes: usize) {
        if seqlen_offsets.is_empty() {
            return;
        }
        let active_end = self
            .recurrence_abandon_layer(passes.max(1))
            .unwrap_or(self.cache_layers);
        let mut hybrid = self.cache.hybrid();
        let Some(slots) = hybrid.state_indices_host().map(|s| s.to_vec()) else {
            return;
        };
        if slots.len() != seqlen_offsets.len() {
            return;
        }
        for (layer_idx, layer) in hybrid.caches.iter_mut().enumerate() {
            if layer_idx >= active_end && layer_idx < self.cache_layers {
                continue;
            }
            if let HybridLayerCache::Recurrent(pool) = layer {
                for (&slot, &offset) in slots.iter().zip(seqlen_offsets.iter()) {
                    // Only advance pools that participated in this sequence's prefill/passes:
                    // on looped Zen 7 (`num_loops = 3`), a `passes = 1` sequence leaves higher-pass
                    // pools at offset 0. Advancing untouched higher-pass pools makes a subsequent
                    // speculative `rewind_recurrent` try to rewind them and fail with
                    // "the last forward kept no trail".
                    if pool.get_seqlen_offset(slot as usize) > 0 {
                        pool.set_seqlen_offset(slot as usize, offset + 1);
                    }
                }
            }
        }
    }

    /// Precompute the PLE n-gram embedding tensor on host and upload to the model device.
    /// Used by the CUDA/ROCm decode graph path to stage `g` in a stable `Var` before
    /// `graph.launch()` so graph capture and replay perform zero `DtoH` syncs.
    #[allow(dead_code)]
    pub fn embed_ngram(&self, prior: &[Vec<u32>], input_ids: &Tensor) -> Result<Tensor> {
        self.embed_ngram_with_snapshot(
            prior,
            input_ids,
            None,
            &crate::memory::RequestMemoryScope::all(),
        )
    }

    /// Same as [`Self::embed_ngram`], binding the sparse row overlay lookup to a specific
    /// request-pinned [`crate::memory::OverlaySnapshot`] and [`crate::memory::RequestMemoryScope`]
    /// so graph keying and staged rows cannot race across concurrent mounts/unmounts or tenants.
    #[allow(dead_code)]
    pub(crate) fn embed_ngram_with_snapshot(
        &self,
        prior: &[Vec<u32>],
        input_ids: &Tensor,
        snapshot: Option<&Arc<crate::memory::OverlaySnapshot>>,
        scope: &crate::memory::RequestMemoryScope,
    ) -> Result<Tensor> {
        self.embed_ngram_with_snapshot_and_host(prior, input_ids, None, snapshot, scope)
    }

    /// Same as [`Self::embed_ngram_with_snapshot`], consuming host-resident single-token decode
    /// IDs when available so the caller avoids a synchronous `input_ids.to_vec2()` GPU->CPU stall.
    #[allow(dead_code)]
    pub(crate) fn embed_ngram_with_snapshot_and_host(
        &self,
        prior: &[Vec<u32>],
        input_ids: &Tensor,
        host_tokens: Option<&[u32]>,
        snapshot: Option<&Arc<crate::memory::OverlaySnapshot>>,
        scope: &crate::memory::RequestMemoryScope,
    ) -> Result<Tensor> {
        let Some(ngram) = self.layers[self.ngram_layer].ngram.as_ref() else {
            hanzo_ml::bail!("layer {} has no n-gram block", self.ngram_layer);
        };
        let ids: Vec<Vec<u32>> = match host_tokens {
            Some(toks) if toks.len() == prior.len() && input_ids.dims() == [toks.len(), 1] => {
                toks.iter().map(|&t| vec![t]).collect()
            }
            _ => input_ids.to_vec2::<u32>()?,
        };
        let tokens = ids.len() * ids.first().map_or(0, Vec::len);
        if let Some(snap) = snapshot {
            if snap.is_active() {
                let sel = snap.select_banks(tokens, Some(ngram.head_width()?), scope, None, 0);
                return ngram.embed_selected(prior, &ids, &self.device, Some(&sel));
            }
            let empty = crate::memory::OverlaySelection::empty(Arc::clone(snap), tokens);
            return ngram.embed_selected(prior, &ids, &self.device, Some(&empty));
        }
        ngram.embed(prior, &ids, &self.device)
    }

    /// Handle to the MVCC [`crate::memory::SparseMemoryOverlay`] attached to this model's PLE
    /// n-gram block, preserving the immutable pretrained table `E_0`.
    pub fn memory_overlay(&self) -> Option<Arc<crate::memory::SparseMemoryOverlay>> {
        self.layers
            .get(self.ngram_layer)
            .and_then(|l| l.ngram.as_ref())
            .map(|n| Arc::clone(n.overlay()))
    }

    /// Pin the current immutable [`crate::memory::OverlaySnapshot`] for a request or decode step.
    pub fn memory_overlay_snapshot(&self) -> Result<Option<Arc<crate::memory::OverlaySnapshot>>> {
        match self.memory_overlay() {
            Some(overlay) => Ok(Some(overlay.snapshot()?)),
            None => Ok(None),
        }
    }

    /// Expose a thread-safe handle to the live MVCC memory overlay + model PLE compatibility metadata.
    pub fn memory_overlay_handle(&self) -> Option<crate::memory::LiveMemoryOverlayHandle> {
        let ngram = self.layers.get(self.ngram_layer)?.ngram.as_ref()?;
        let head_width = ngram.head_width().ok()?;
        let ple_fp = ngram.ple_hash_fingerprint();
        Some(crate::memory::LiveMemoryOverlayHandle::new(
            Arc::clone(ngram.overlay()),
            head_width,
            ple_fp,
        ))
    }

    /// Current monotone MVCC revision of the mounted memory overlay (`0` = pure immutable base).
    pub fn overlay_rev(&self) -> u32 {
        self.memory_overlay().map_or(0, |o| o.rev())
    }

    /// Per-head embedding width of the PLE n-gram table (for compiling compatible `.hmem` banks).
    pub fn ple_head_width(&self) -> Result<usize> {
        let Some(ngram) = self.layers[self.ngram_layer].ngram.as_ref() else {
            hanzo_ml::bail!("layer {} has no n-gram block", self.ngram_layer);
        };
        ngram.head_width()
    }

    /// Deterministic hex fingerprint of this model's PLE hash parameters.
    pub fn ple_hash_fingerprint(&self) -> Result<String> {
        let Some(ngram) = self.layers[self.ngram_layer].ngram.as_ref() else {
            hanzo_ml::bail!("layer {} has no n-gram block", self.ngram_layer);
        };
        Ok(ngram.ple_hash_fingerprint())
    }

    /// Hash `chunk` after `prior` using this model's exact PLE n-gram hash constants.
    pub fn ple_hash_rows(&self, prior: &[u32], chunk: &[u32]) -> Result<Vec<u32>> {
        let Some(ngram) = self.layers[self.ngram_layer].ngram.as_ref() else {
            hanzo_ml::bail!("layer {} has no n-gram block", self.ngram_layer);
        };
        Ok(ngram.hash_rows(prior, chunk))
    }

    /// Number of PLE heads per token.
    pub fn ple_num_heads(&self) -> Result<usize> {
        let Some(ngram) = self.layers[self.ngram_layer].ngram.as_ref() else {
            hanzo_ml::bail!("layer {} has no n-gram block", self.ngram_layer);
        };
        Ok(ngram.num_heads())
    }

    /// Number of Hyper-Connection residual streams (4 on Zen 7).
    pub fn num_streams(&self) -> usize {
        self.streams
    }

    /// The number of decoder layers.
    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    /// Reset the hybrid recurrent + KV cache and bind single-sequence slot `0` (for standalone
    /// evaluation and Stage-1 semantic memory compilation).
    pub fn reset_single_slot_cache(&self) -> Result<()> {
        let mut cache = self.cache.hybrid();
        cache.reset();
        let slot = cache.allocate_seq().unwrap_or(0) as u32;
        cache.set_state_indices(Some(Tensor::new(&[slot], &self.device)?));
        cache.set_state_indices_host(Some(vec![slot]));
        Ok(())
    }

    /// Index of the decoder layer carrying the PLE hashed n-gram memory block.
    pub fn ple_layer_index(&self) -> usize {
        self.ngram_layer
    }

    /// Returns `Some((num_k_heads, num_v_heads, head_v_dim))` when linear-attention `out_proj`
    /// columns are stored in tiled GGUF/native order rather than HF grouped order.
    pub fn gdn_tiled_v_heads(&self) -> Option<(usize, usize, usize)> {
        self.layers.iter().find_map(|l| match &l.mix {
            LayerImpl::LinearAttention(gdn) => gdn.tiled_v_heads(),
            LayerImpl::FullAttention(_) => None,
        })
    }

    /// Builds the differentiable PLE embedding `e_base + scatter_add(ple_rows.deltas)` (`[1, seq, embed_dim]`)
    /// on `self.device` so first-order autograd flows directly into sparse trainable PLE rows.
    pub fn ple_embed_with_deltas(
        &self,
        input_ids: &Tensor,
        ple_rows: &crate::models::zen7_train::PleRowTable,
    ) -> Result<Tensor> {
        let Some(ngram) = self.layers[self.ngram_layer].ngram.as_ref() else {
            hanzo_ml::bail!("layer {} has no n-gram block", self.ngram_layer);
        };
        let toks = input_ids.to_vec2::<u32>()?;
        if toks.len() != 1 {
            hanzo_ml::bail!(
                "ple_embed_with_deltas expects batch size 1, got {}",
                toks.len()
            );
        }
        let seq = toks[0].len();
        let e_base = ngram.embed_selected(&[Vec::new()], &toks, &self.device, None)?;
        let rows = ngram.hash_rows(&[], &toks[0]);
        let total_slots = rows.len();
        let head_width = ngram.head_width()?;
        let embed_dim = total_slots / seq.max(1) * head_width;

        let mut hit_pos: Vec<u32> = Vec::new();
        let mut hit_slots: Vec<u32> = Vec::new();
        for (idx, &row_id) in rows.iter().enumerate() {
            if let Some(slot) = ple_rows.slot_of(row_id) {
                hit_pos.push(idx as u32);
                hit_slots.push(slot as u32);
            }
        }
        if hit_pos.is_empty() {
            return Ok(e_base);
        }
        let dev = ple_rows.deltas.device();
        let pos_t = Tensor::new(hit_pos, dev)?;
        let slot_t = Tensor::new(hit_slots, dev)?;
        let picked = ple_rows.deltas.as_tensor().index_select(&slot_t, 0)?;
        let zeros = Tensor::zeros((total_slots, head_width), DType::F32, dev)?;
        let delta = zeros
            .index_add(&pos_t, &picked, 0)?
            .reshape((1, seq, embed_dim))?;
        let delta = if delta.device().same_device(&self.device) {
            delta
        } else {
            delta.to_device(&self.device)?
        };
        (e_base.to_dtype(DType::F32)? + delta)?.to_dtype(e_base.dtype())
    }

    /// Differentiable per-token mean PLE gate `[1, seq]` (F32) entering `ngram_layer`, for
    /// discriminative MoDE / PLE routing loss (`L_routing`).
    pub fn ple_gate_differentiable(
        &self,
        input_ids: &Tensor,
        ple_rows: Option<&crate::models::zen7_train::PleRowTable>,
    ) -> Result<Tensor> {
        let Some(ngram) = self.layers[self.ngram_layer].ngram.as_ref() else {
            hanzo_ml::bail!("layer {} has no n-gram block", self.ngram_layer);
        };
        let (b_sz, seq_len) = input_ids.dims2()?;
        let e_ple = match ple_rows {
            Some(tbl) => self.ple_embed_with_deltas(input_ids, tbl)?,
            None => ngram.embed_selected(
                &[Vec::new()],
                &input_ids.to_vec2::<u32>()?,
                &self.device,
                None,
            )?,
        };
        self.reset_single_slot_cache()?;
        let emb = self.tok_embeddings.forward(input_ids)?;
        let mut x = expand(&emb, self.streams)?;
        let mut hybrid_cache = self.cache.hybrid();
        let trail = hybrid_cache.records_trail(seq_len);
        let state_indices = hybrid_cache.state_indices().cloned();
        let state_indices_host: Option<Vec<u32>> =
            hybrid_cache.state_indices_host().map(|s| s.to_vec());
        let slots = || -> Result<PoolSlots<'_>> {
            if b_sz == 1 {
                let slot = state_indices_host
                    .as_ref()
                    .and_then(|s| s.first().copied())
                    .ok_or_else(|| hanzo_ml::Error::msg("missing host recurrent state index"))?;
                Ok(PoolSlots::One {
                    slot: slot as usize,
                    offset: 0,
                })
            } else {
                match (state_indices.as_ref(), state_indices_host.as_deref()) {
                    (Some(device), Some(host)) => Ok(PoolSlots::Many { device, host }),
                    _ => Err(hanzo_ml::Error::msg("missing recurrent state indices")),
                }
            }
        };
        let mask = CausalMasker.make_causal_mask(
            input_ids,
            &*hybrid_cache as &dyn PastKvLenCache,
            self.dtype,
            &CausalMaskConfig::gguf(),
        )?;
        let mask = if let Some(ref mapper) = self.mapper {
            DeviceMappedMask::new(mask, &**mapper)?
        } else {
            DeviceMappedMask::from_single(mask)
        };
        let cos_sin = text_mrope(&self.rotary, &self.device, &[0], seq_len, emb.dtype(), None)?;
        let side = self.cache_layers;
        let mut step = Step {
            cache: &mut *hybrid_cache,
            slots: &slots,
            trail,
            mask: &mask,
            cos_sin: &cos_sin,
            paged: None,
            kv_layer: 0,
            ngram: None,
            side,
            index: None,
            capture_attn_in: None,
            tap_mid: None,
            tap_block: None,
            overlay_selection: None,
            router_bias: None,
            adapters: &[],
            deltas: &[],
            active_rows: None,
            zen8_ttt: None,
        };
        let mut pending: Option<crate::models::hyper::PendingWrite> = None;
        for (i, layer) in self.layers.iter().enumerate().take(self.ngram_layer) {
            if let Some(ref mapper) = self.mapper {
                x = crate::models::hyper::flush_pending(x, pending.take())?;
                x = mapper.map(x, i)?;
            }
            let (next_x, next_pending) = layer.forward(i, x, pending, &mut step)?;
            x = next_x;
            pending = next_pending;
        }
        x = crate::models::hyper::flush_pending(x, pending)?;
        ngram.differentiable_gate(&x, &e_ple)
    }

    /// The gradients of `loss(logits)` to `vars` for one sequence, with only each layer's input
    /// kept: the layers are recomputed last to first. Returns the loss and one gradient per var.
    pub fn checkpointed_grads(
        &self,
        input_ids: &Tensor,
        vars: &[hanzo_ml::Var],
        loss: impl Fn(&Tensor) -> Result<Tensor>,
    ) -> Result<(Tensor, Vec<Option<Tensor>>)> {
        self.checkpointed_grads_with_ple_rows(input_ids, vars, None, loss)
    }

    /// [`Self::checkpointed_grads`] with optional differentiable sparse PLE row deltas injected
    /// into `ngram_layer`.
    pub fn checkpointed_grads_with_ple_rows(
        &self,
        input_ids: &Tensor,
        vars: &[hanzo_ml::Var],
        ple_rows: Option<&crate::models::zen7_train::PleRowTable>,
        loss: impl Fn(&Tensor) -> Result<Tensor>,
    ) -> Result<(Tensor, Vec<Option<Tensor>>)> {
        let seq = input_ids.dim(1)?;
        let run = |ngram_override: Option<&Tensor>| -> Result<Tensor> {
            self.reset_single_slot_cache()?;
            self.forward_inner(
                input_ids,
                &[vec![]],
                ngram_override,
                &[0],
                vec![(0, seq)],
                None,
                false,
                &[],
                &[],
                &[],
                &[],
                &[],
                &[],
            )
        };
        let e_fwd = ple_rows
            .map(|tbl| self.ple_embed_with_deltas(input_ids, tbl))
            .transpose()?;
        *self.ckpt.lock().expect("ckpt") = Some(Ckpt::Forward {
            inputs: Vec::new(),
            last: None,
        });
        let logits = run(e_fwd.as_ref());
        let held = self.ckpt.lock().expect("ckpt").take();
        let (
            logits,
            Some(Ckpt::Forward {
                inputs,
                last: Some(last),
            }),
        ) = (logits?, held)
        else {
            hanzo_ml::bail!("the checkpointed forward kept nothing");
        };
        let value = loss(&logits)?;
        let grads = value.backward()?;
        let cotangent = grads
            .get(last.as_tensor())
            .ok_or_else(|| hanzo_ml::Error::msg("the head has no gradient to the last layer"))?
            .clone();
        let e_bwd = ple_rows
            .map(|tbl| self.ple_embed_with_deltas(input_ids, tbl))
            .transpose()?;
        *self.ckpt.lock().expect("ckpt") = Some(Ckpt::Backward {
            inputs,
            cotangent,
            vars: vars.to_vec(),
            sink: vec![None; vars.len()],
        });
        let again = run(e_bwd.as_ref());
        let held = self.ckpt.lock().expect("ckpt").take();
        again?;
        let Some(Ckpt::Backward { sink, .. }) = held else {
            hanzo_ml::bail!("the recompute pass kept nothing");
        };
        Ok((value.detach(), sink))
    }

    /// Logits `[1, seq, vocab]` for every position of one sequence from a clean state, for training.
    pub fn forward_train(&self, input_ids: &Tensor) -> Result<Tensor> {
        self.forward_train_with_ple_rows(input_ids, None)
    }

    /// [`Self::forward_train`] with optional differentiable sparse PLE row deltas injected into
    /// `ngram_layer`.
    pub fn forward_train_with_ple_rows(
        &self,
        input_ids: &Tensor,
        ple_rows: Option<&crate::models::zen7_train::PleRowTable>,
    ) -> Result<Tensor> {
        let seq = input_ids.dim(1)?;
        let e_override = ple_rows
            .map(|tbl| self.ple_embed_with_deltas(input_ids, tbl))
            .transpose()?;
        self.reset_single_slot_cache()?;
        self.forward_inner(
            input_ids,
            &[vec![]],
            e_override.as_ref(),
            &[0],
            vec![(0, seq)],
            None,
            false,
            &[],
            &[],
            &[],
            &[],
            &[],
            &[],
        )
    }

    /// [`Self::forward_train`], also returning every layer's output `[1, seq, streams, hidden]`
    /// with a zero [`hanzo_ml::Var`] added to it (its gradient is that output's), and the head's
    /// input, all attached to the graph.
    pub fn forward_taps(&self, input_ids: &Tensor) -> Result<(Taps, Tensor)> {
        *self.taps.lock().expect("taps") = Some(Taps::default());
        let logits = self.forward_train(input_ids);
        let taps = self.taps.lock().expect("taps").take().unwrap_or_default();
        Ok((taps, logits?))
    }

    /// Runs a pure frozen forward pass (zero backbone autograd graph) and captures the exact
    /// last-layer `mlp.shared_expert.down_proj` inputs, scalar gate, MoE base output, and
    /// hyper-connection injection logits for Tier 2 closed-form AlphaEdit weight-space editing.
    ///
    /// Allocates an isolated temporary `HybridCache` recurrent slot (and saves/restores active
    /// `state_indices`) so running in-process inside a live `hanzo-server` never disturbs active
    /// concurrent requests or PagedAttention KV blocks.
    /// Runs a pure frozen forward pass (zero autograd overhead) and captures post-mixing,
    /// pre-MoE shared-expert activations for every layer in `start_layer..=end_layer` plus the
    /// exact final-layer tail `(x_mid, inj, act_unrot, shared_gate, base_moe_out, base_logits)`.
    ///
    /// Allocates an isolated temporary recurrent slot from the `HybridCache` pool (and restores
    /// `state_indices`) and optionally applies an isolated `delta_override` strictly for this
    /// forward pass so live `hanzo-server` requests and PagedAttention KV blocks are never touched.
    pub fn capture_layers_alphaedit(
        &self,
        input_ids: &Tensor,
        start_layer: usize,
        end_layer: usize,
        delta_override: Option<Arc<hanzo_quant::CompressedDeltaBundle>>,
    ) -> Result<crate::models::zen7_tier2::MultiLayerAlphaEditCapture> {
        let Some(last_idx) = self.layers.len().checked_sub(1) else {
            hanzo_ml::bail!("Zen 7 model has zero decoder layers");
        };
        let end = end_layer.min(last_idx);
        let start = start_layer.min(end);
        let seq = input_ids.dim(1)?;

        // Allocate an isolated temporary recurrent slot when the pool has free slots; fall back
        // to `reset_single_slot_cache()` for standalone single-slot offline/test models.
        let (prev_indices, prev_host, tmp_slot) = {
            let mut cache = self.cache.hybrid();
            let prev_idx = cache.state_indices().cloned();
            let prev_h = cache.state_indices_host().map(|s| s.to_vec());
            if let Some(slot) = cache.allocate_seq() {
                cache.reset_seq(slot)?;
                for layer_cache in &mut cache.caches {
                    if let crate::kv_cache::HybridLayerCache::Attention(attn) = layer_cache {
                        attn.reset();
                    }
                }
                cache.set_state_indices(Some(Tensor::new(&[slot as u32], &self.device)?));
                cache.set_state_indices_host(Some(vec![slot as u32]));
                (prev_idx, prev_h, Some(slot))
            } else {
                drop(cache);
                self.reset_single_slot_cache()?;
                (prev_idx, prev_h, None)
            }
        };

        // Always capture `last_idx` in addition to `start..=end` so the tail solve has exact
        // final-layer tensors even when `end < last_idx`.
        let cap_end = end.max(last_idx);
        *self.capture_layer_mids.lock().expect("capture_layer_mids") =
            Some((start, cap_end, Vec::new()));
        *self
            .transient_delta_override
            .lock()
            .expect("transient_delta_override") = delta_override;

        let base_logits_res = self.forward_inner(
            input_ids,
            &[vec![]],
            None,
            &[0],
            vec![(0, seq)],
            None,
            false,
            &[],
            &[],
            &[],
            &[],
            &[],
            &[],
        );

        *self
            .transient_delta_override
            .lock()
            .expect("transient_delta_override") = None;
        let captured = self
            .capture_layer_mids
            .lock()
            .expect("capture_layer_mids")
            .take()
            .map(|(_, _, v)| v)
            .unwrap_or_default();

        // Always release temporary slot and restore previous cache indices (even on error).
        if let Some(slot) = tmp_slot {
            let mut cache = self.cache.hybrid();
            cache.free_seq(slot);
            for layer_cache in &mut cache.caches {
                if let crate::kv_cache::HybridLayerCache::Attention(attn) = layer_cache {
                    attn.reset();
                }
            }
            cache.set_state_indices(prev_indices);
            cache.set_state_indices_host(prev_host);
        }

        let base_logits = base_logits_res?.detach();
        let mut by_layer: std::collections::BTreeMap<usize, Tensor> =
            captured.into_iter().collect();

        let x_mid_last = by_layer
            .get(&last_idx)
            .ok_or_else(|| {
                hanzo_ml::Error::msg(format!(
                    "failed to capture last-layer x_mid at layer {last_idx}"
                ))
            })?
            .detach();
        let last = &self.layers[last_idx];
        let (u_moe_last, inj_last) = last.ffn.mix(&x_mid_last)?;
        let (u_moe_last, inj_last) = (u_moe_last.detach(), inj_last.detach());
        let (act_unrot_last, shared_gate_last, base_moe_out_last) =
            last.moe.capture_shared_down_io(&u_moe_last)?;

        let mut layers_io = Vec::with_capacity(end - start + 1);
        for l in start..=end {
            if l == last_idx {
                layers_io.push(crate::models::zen7_tier2::LayerAlphaEditIo {
                    layer_idx: l,
                    act_unrot: act_unrot_last.clone(),
                    shared_gate: shared_gate_last.clone(),
                });
            } else {
                let x_mid_l = by_layer
                    .remove(&l)
                    .ok_or_else(|| {
                        hanzo_ml::Error::msg(format!("failed to capture x_mid at layer {l}"))
                    })?
                    .detach();
                let (u_moe_l, _) = self.layers[l].ffn.mix(&x_mid_l)?;
                let (act_unrot_l, shared_gate_l, _) = self.layers[l]
                    .moe
                    .capture_shared_down_io(&u_moe_l.detach())?;
                layers_io.push(crate::models::zen7_tier2::LayerAlphaEditIo {
                    layer_idx: l,
                    act_unrot: act_unrot_l,
                    shared_gate: shared_gate_l,
                });
            }
        }

        let last_tail = crate::models::zen7_tier2::LastLayerAlphaEditTail {
            layer_idx: last_idx,
            x_mid: x_mid_last,
            inj: inj_last,
            act_unrot: act_unrot_last,
            shared_gate: shared_gate_last,
            base_moe_out: base_moe_out_last,
            base_logits,
        };
        Ok(crate::models::zen7_tier2::MultiLayerAlphaEditCapture {
            layers: layers_io,
            last_tail,
        })
    }

    pub fn capture_last_layer_alphaedit_tail(
        &self,
        input_ids: &Tensor,
    ) -> Result<crate::models::zen7_tier2::LastLayerAlphaEditTail> {
        let Some(last_idx) = self.layers.len().checked_sub(1) else {
            hanzo_ml::bail!("Zen 7 model has zero decoder layers");
        };
        Ok(self
            .capture_layers_alphaedit(input_ids, last_idx, last_idx, None)?
            .last_tail)
    }

    /// Dequantizes `lm_head` (`self.output`) once into `[vocab, hidden]` of `dtype` for fast,
    /// differentiable Tier 2 target-vector optimization on quantized GGUF/NVFP4/FP8 checkpoints.
    pub fn dequantize_output_weight(&self, dtype: DType) -> Result<Tensor> {
        self.output.dequantize_w()?.to_dtype(dtype)
    }

    /// Evaluates exact final logits from cached last-layer tail tensors plus an additive
    /// `shared_expert.down_proj` output residual `delta_down` (`[1, m, hidden]`).
    ///
    /// Because `layers[last].mlp` sits after the final attention/GDN mixing block, this tail
    /// evaluation is 100% causally exact with zero backbone recomputation. When `w_out_t`
    /// (`[hidden, vocab]`) is supplied, `lm_head` runs as a single differentiable dense GEMM
    /// instead of re-dequantizing GGUF/NVFP4 weights on every step.
    pub fn eval_last_layer_tail_logits(
        &self,
        x_mid: &Tensor,
        inj: &Tensor,
        base_moe_out: &Tensor,
        shared_gate: &Tensor,
        delta_down: &Tensor,
    ) -> Result<Tensor> {
        self.eval_last_layer_tail_logits_cached(
            x_mid,
            inj,
            base_moe_out,
            shared_gate,
            delta_down,
            None,
        )
    }

    /// [`Self::eval_last_layer_tail_logits`] with an optional pre-transposed `lm_head` weight
    /// `w_out_t` (`[hidden, vocab]`) cached across optimization steps.
    pub fn eval_last_layer_tail_logits_cached(
        &self,
        x_mid: &Tensor,
        inj: &Tensor,
        base_moe_out: &Tensor,
        shared_gate: &Tensor,
        delta_down: &Tensor,
        w_out_t: Option<&Tensor>,
    ) -> Result<Tensor> {
        let dtype = base_moe_out.dtype();
        let gated_delta = delta_down
            .to_dtype(dtype)?
            .broadcast_mul(&shared_gate.to_dtype(dtype)?)?;
        let moe_out = (base_moe_out + gated_delta)?;
        let x_final = crate::models::hyper::combine(x_mid, &moe_out, inj)?;
        let x_final = if !x_final.device().same_device(&self.device) {
            x_final.to_device(&self.device)?
        } else {
            x_final
        };
        let h = self.head.mix_differentiable(&self.head.norm(&x_final)?)?;
        let h_c = h.contiguous()?;
        if let Some(wt) = w_out_t {
            h_c.to_dtype(wt.dtype())?.broadcast_matmul(wt)
        } else {
            let out_q = crate::models::zen7_lora::LoraQuant::frozen(self.output.clone());
            out_q.forward(&h_c)
        }
    }

    /// Gather immutable base PLE embeddings `e_0` (`[seq, embed_dim]`, F32 CPU) and base
    /// `ple_value(e_0)` (`[seq, hidden]`, F32 CPU) without mounted overlays.
    pub fn ple_base_embed_and_value(
        &self,
        prior: &[u32],
        chunk: &[u32],
    ) -> Result<(Tensor, Tensor)> {
        let Some(ngram) = self.layers[self.ngram_layer].ngram.as_ref() else {
            hanzo_ml::bail!("layer {} has no n-gram block", self.ngram_layer);
        };
        ngram.base_embed_and_value_f32(prior, chunk, &self.device, self.dtype)
    }

    /// Extract `(w_key, w_value, norm_query, norm_key)` in F32 on CPU from the live PLE block.
    pub fn ple_weights_f32(&self) -> Result<(Tensor, Tensor, Tensor, Tensor)> {
        let Some(ngram) = self.layers[self.ngram_layer].ngram.as_ref() else {
            hanzo_ml::bail!("layer {} has no n-gram block", self.ngram_layer);
        };
        ngram.key_value_norm_weights_f32(&self.device, self.dtype)
    }

    /// Run `tok_embeddings -> expand -> layers[0..ngram_layer]` on a fresh slot-0 cache and return
    /// the exact 4-stream tensor `[1, seq, streams, hidden]` (F32 CPU) entering the PLE layer.
    pub fn capture_ple_layer_input(&self, input_ids: &Tensor) -> Result<Tensor> {
        self.reset_single_slot_cache()?;
        let (b_sz, seq_len) = input_ids.dims2()?;
        let e = self.tok_embeddings.forward(input_ids)?;
        let mut x = expand(&e, self.streams)?;
        let mut hybrid_cache = self.cache.hybrid();
        let trail = hybrid_cache.records_trail(seq_len);
        let state_indices = hybrid_cache.state_indices().cloned();
        let state_indices_host: Option<Vec<u32>> =
            hybrid_cache.state_indices_host().map(|s| s.to_vec());
        let slots = || -> Result<PoolSlots<'_>> {
            if b_sz == 1 {
                let slot = state_indices_host
                    .as_ref()
                    .and_then(|s| s.first().copied())
                    .ok_or_else(|| hanzo_ml::Error::msg("missing host recurrent state index"))?;
                Ok(PoolSlots::One {
                    slot: slot as usize,
                    offset: 0,
                })
            } else {
                PoolSlots::many(state_indices.as_ref(), state_indices_host.as_deref())
            }
        };
        let mask = CausalMasker.make_causal_mask(
            input_ids,
            &*hybrid_cache as &dyn PastKvLenCache,
            self.dtype,
            &CausalMaskConfig::gguf(),
        )?;
        let mask = if let Some(ref mapper) = self.mapper {
            DeviceMappedMask::new(mask, &**mapper)?
        } else {
            DeviceMappedMask::from_single(mask)
        };
        let cos_sin = text_mrope(&self.rotary, &self.device, &[0], seq_len, e.dtype(), None)?;
        let side = self.cache_layers;
        let mut step = Step {
            cache: &mut *hybrid_cache,
            slots: &slots,
            trail,
            mask: &mask,
            cos_sin: &cos_sin,
            paged: None,
            kv_layer: 0,
            ngram: None,
            side,
            index: None,
            capture_attn_in: None,
            tap_mid: None,
            tap_block: None,
            overlay_selection: None,
            router_bias: None,
            adapters: &[],
            deltas: &[],
            active_rows: None,
            zen8_ttt: None,
        };
        let mut pending: Option<crate::models::hyper::PendingWrite> = None;
        for (i, layer) in self.layers.iter().enumerate().take(self.ngram_layer) {
            if let Some(ref mapper) = self.mapper {
                if mapper
                    .device_for(i, false)
                    .is_some_and(|dev| !dev.same_device(x.device()))
                {
                    x = crate::models::hyper::flush_pending(x, pending.take())?;
                    x = mapper.map(x, i)?;
                }
            }
            let (next_x, next_pending) = layer.forward(i, x, pending, &mut step)?;
            x = next_x;
            pending = next_pending;
        }
        let x = crate::models::hyper::flush_pending(x, pending)?;
        x.to_dtype(DType::F32)?.to_device(&Device::Cpu)
    }

    /// Computes the PLE n-gram embedding tensor on the model's device outside graph capture/replay
    /// so the captured forward never performs a DtoH `input_ids.to_vec2()` sync.
    #[allow(dead_code)]
    pub(crate) fn compute_decode_ngram_embed(
        &self,
        prior: &[Vec<u32>],
        input_ids: &Tensor,
    ) -> Result<Tensor> {
        self.embed_ngram(prior, input_ids)
    }

    /// Computes the PLE n-gram embedding tensor pinned to `snapshot` and `scope` for atomic graph
    /// keying and tenant-isolated staged rows.
    #[allow(dead_code)]
    pub(crate) fn compute_decode_ngram_embed_pinned(
        &self,
        prior: &[Vec<u32>],
        input_ids: &Tensor,
        snapshot: Option<&Arc<crate::memory::OverlaySnapshot>>,
        scope: &crate::memory::RequestMemoryScope,
    ) -> Result<Tensor> {
        self.embed_ngram_with_snapshot(prior, input_ids, snapshot, scope)
    }

    /// Zero-sync variant of [`Self::compute_decode_ngram_embed_pinned`] accepting host-resident
    /// decode token IDs from `PagedAttentionInputMetadata::decode_tokens_cpu`.
    #[allow(dead_code)]
    pub(crate) fn compute_decode_ngram_embed_pinned_with_host(
        &self,
        prior: &[Vec<u32>],
        input_ids: &Tensor,
        host_tokens: Option<&[u32]>,
        snapshot: Option<&Arc<crate::memory::OverlaySnapshot>>,
        scope: &crate::memory::RequestMemoryScope,
    ) -> Result<Tensor> {
        self.embed_ngram_with_snapshot_and_host(prior, input_ids, host_tokens, snapshot, scope)
    }

    /// Effective recurrence pass count for single-sequence decode graph keying.
    #[allow(dead_code)]
    pub(crate) fn effective_decode_passes(&self, passes: &[usize]) -> usize {
        passes
            .first()
            .copied()
            .unwrap_or_else(|| self.looped.as_ref().map_or(1, |l| l.limits.default))
    }

    /// Single-token decode forward for CUDA/ROCm graph capture, taking precomputed `ngram_embed`
    /// from a stable device buffer and skipping host-side `slot_mappings` DtoH syncs.
    #[allow(dead_code)]
    pub fn forward_decode_graph(
        &self,
        input_ids: &Tensor,
        ngram_embed: &Tensor,
        seqlen_offsets: &[usize],
        context_lens: Vec<(usize, usize)>,
        metadata: Option<(Vec<(Tensor, Tensor)>, &PagedAttentionInputMetadata)>,
    ) -> Result<Tensor> {
        self.forward_decode_graph_with_passes(
            input_ids,
            ngram_embed,
            seqlen_offsets,
            context_lens,
            metadata,
            &[],
        )
    }

    /// Same as [`Self::forward_decode_graph`], forwarding explicit per-sequence recurrence pass
    /// counts (`--num-loops 1..=3`) so looped Zen 7 models capture one CUDA graph per pass count.
    #[allow(dead_code)]
    pub fn forward_decode_graph_with_passes(
        &self,
        input_ids: &Tensor,
        ngram_embed: &Tensor,
        seqlen_offsets: &[usize],
        context_lens: Vec<(usize, usize)>,
        metadata: Option<(Vec<(Tensor, Tensor)>, &PagedAttentionInputMetadata)>,
        passes: &[usize],
    ) -> Result<Tensor> {
        self.forward_decode_graph_with_passes_and_adapters(
            input_ids,
            ngram_embed,
            seqlen_offsets,
            context_lens,
            metadata,
            passes,
            &[],
        )
    }

    /// Same as [`Self::forward_decode_graph_with_passes`], forwarding explicit per-sequence
    /// adapter / `DeltaStack` SKUs so personalized Zen 7 decode executes inside captured graphs.
    #[allow(clippy::too_many_arguments)]
    #[allow(dead_code)]
    pub fn forward_decode_graph_with_passes_and_adapters(
        &self,
        input_ids: &Tensor,
        ngram_embed: &Tensor,
        seqlen_offsets: &[usize],
        context_lens: Vec<(usize, usize)>,
        metadata: Option<(Vec<(Tensor, Tensor)>, &PagedAttentionInputMetadata)>,
        passes: &[usize],
        adapter_skus: &[Option<String>],
    ) -> Result<Tensor> {
        self.forward_inner(
            input_ids,
            &[],
            Some(ngram_embed),
            seqlen_offsets,
            context_lens,
            metadata,
            true,
            &[],
            &[],
            passes,
            adapter_skus,
            &[],
            &[],
        )
    }

    /// Logits for `input_ids` (batch, seq). `prior[b]` holds the tokens before sequence b's chunk
    /// that the n-gram hash reads (at most `ngram_size - 1`, fewer at the sequence start).
    pub fn forward(
        &self,
        input_ids: &Tensor,
        prior: &[Vec<u32>],
        seqlen_offsets: &[usize],
        context_lens: Vec<(usize, usize)>,
        metadata: Option<(Vec<(Tensor, Tensor)>, &PagedAttentionInputMetadata)>,
    ) -> Result<Tensor> {
        let all = [crate::memory::RequestMemoryScope::all()];
        self.forward_inner(
            input_ids,
            prior,
            None,
            seqlen_offsets,
            context_lens,
            metadata,
            false,
            &all,
            &[],
            &[],
            &[],
            &[],
            &[],
        )
    }

    /// Same as [`Self::forward`], pinning an explicit tenant [`crate::memory::RequestMemoryScope`]
    /// and optional immutable [`crate::memory::OverlaySnapshot`] across the entire forward pass.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_scope(
        &self,
        input_ids: &Tensor,
        prior: &[Vec<u32>],
        seqlen_offsets: &[usize],
        context_lens: Vec<(usize, usize)>,
        metadata: Option<(Vec<(Tensor, Tensor)>, &PagedAttentionInputMetadata)>,
        scope: &crate::memory::RequestMemoryScope,
        pinned_snapshot: Option<Arc<crate::memory::OverlaySnapshot>>,
    ) -> Result<Tensor> {
        let scopes = [scope.clone()];
        let snaps = [pinned_snapshot];
        self.forward_inner(
            input_ids,
            prior,
            None,
            seqlen_offsets,
            context_lens,
            metadata,
            false,
            &scopes,
            &snaps,
            &[],
            &[],
            &[],
            &[],
        )
    }

    /// Same as [`Self::forward`], isolating every sequence `b` in a continuous batch to its own
    /// pinned [`crate::memory::OverlaySnapshot`] and authorized [`crate::memory::RequestMemoryScope`].
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_batch_memory(
        &self,
        input_ids: &Tensor,
        prior: &[Vec<u32>],
        seqlen_offsets: &[usize],
        context_lens: Vec<(usize, usize)>,
        metadata: Option<(Vec<(Tensor, Tensor)>, &PagedAttentionInputMetadata)>,
        scopes: &[crate::memory::RequestMemoryScope],
        pinned_snapshots: &[Option<Arc<crate::memory::OverlaySnapshot>>],
        passes: &[usize],
    ) -> Result<Tensor> {
        self.forward_with_batch_memory_and_adapters(
            input_ids,
            prior,
            seqlen_offsets,
            context_lens,
            metadata,
            scopes,
            pinned_snapshots,
            passes,
            &[],
        )
    }

    /// Same as [`Self::forward_with_batch_memory`], additionally activating per-sequence
    /// SwitchLinear MoE LoRA adapters (`zen7-coder`, `zen7-cyber`) from the shared base pool.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_batch_memory_and_adapters(
        &self,
        input_ids: &Tensor,
        prior: &[Vec<u32>],
        seqlen_offsets: &[usize],
        context_lens: Vec<(usize, usize)>,
        metadata: Option<(Vec<(Tensor, Tensor)>, &PagedAttentionInputMetadata)>,
        scopes: &[crate::memory::RequestMemoryScope],
        pinned_snapshots: &[Option<Arc<crate::memory::OverlaySnapshot>>],
        passes: &[usize],
        adapter_skus: &[Option<String>],
    ) -> Result<Tensor> {
        self.forward_inner(
            input_ids,
            prior,
            None,
            seqlen_offsets,
            context_lens,
            metadata,
            false,
            scopes,
            pinned_snapshots,
            passes,
            adapter_skus,
            &[],
            &[],
        )
    }

    /// Same as [`Self::forward_with_batch_memory_and_adapters`], additionally applying per-sequence
    /// request-scoped latent activation edits (`hanzoai/engine#311`) with zero overhead when empty.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_batch_memory_adapters_and_latent_edits(
        &self,
        input_ids: &Tensor,
        prior: &[Vec<u32>],
        seqlen_offsets: &[usize],
        context_lens: Vec<(usize, usize)>,
        metadata: Option<(Vec<(Tensor, Tensor)>, &PagedAttentionInputMetadata)>,
        scopes: &[crate::memory::RequestMemoryScope],
        pinned_snapshots: &[Option<Arc<crate::memory::OverlaySnapshot>>],
        passes: &[usize],
        adapter_skus: &[Option<String>],
        latent_edits: &[Option<Arc<crate::latent_edit::LatentEditPlan>>],
        latent_edit_recorders: &[Option<Arc<crate::latent_edit::LatentEditReceiptBuilder>>],
    ) -> Result<Tensor> {
        self.forward_inner(
            input_ids,
            prior,
            None,
            seqlen_offsets,
            context_lens,
            metadata,
            false,
            scopes,
            pinned_snapshots,
            passes,
            adapter_skus,
            latent_edits,
            latent_edit_recorders,
        )
    }

    /// Same as [`Self::forward`], accepting an optional precomputed PLE n-gram tensor `g`
    /// staged outside CUDA graph capture to avoid `input_ids.to_vec2()` `DtoH` syncs.
    #[allow(dead_code)]
    pub fn forward_with_ngram(
        &self,
        input_ids: &Tensor,
        precomputed_ngram: Option<&Tensor>,
        prior: &[Vec<u32>],
        seqlen_offsets: &[usize],
        context_lens: Vec<(usize, usize)>,
        metadata: Option<(Vec<(Tensor, Tensor)>, &PagedAttentionInputMetadata)>,
    ) -> Result<Tensor> {
        let all = [crate::memory::RequestMemoryScope::all()];
        self.forward_inner(
            input_ids,
            prior,
            precomputed_ngram,
            seqlen_offsets,
            context_lens,
            metadata,
            false,
            &all,
            &[],
            &[],
            &[],
            &[],
            &[],
        )
    }

    /// Passes each of `b` rows runs: the request's, else the server default.
    fn row_passes(&self, passes: &[usize], b: usize) -> Result<Vec<usize>> {
        let default = self.looped.as_ref().map_or(1, |l| l.limits.default);
        let rows = if passes.is_empty() {
            vec![default; b]
        } else if passes.len() == b {
            passes.to_vec()
        } else {
            hanzo_ml::bail!("{} pass counts for {b} sequences", passes.len());
        };
        let held = self.looped.as_ref().map_or(1, |l| l.unroll.passes);
        if let Some(p) = rows.iter().find(|&&p| p == 0 || p > held) {
            hanzo_ml::bail!("{p} passes requested; this model holds cache for {held}");
        }
        Ok(rows)
    }

    fn kind(&self, l: usize) -> recurrence::Kind {
        match self.layers[l].mix {
            LayerImpl::FullAttention(_) => recurrence::Kind::Attention,
            LayerImpl::LinearAttention(_) => recurrence::Kind::Recurrent,
        }
    }

    /// Attention layers with a QSA index, in cache order.
    fn indexed_layers(&self) -> usize {
        let has = |l: usize| self.layers[l].index.is_some();
        match &self.looped {
            Some(lp) => lp.unroll.expand(&has).len(),
            None => (0..self.layers.len()).filter(|&l| has(l)).count(),
        }
    }

    /// The looped span over `anchor`: every pass the batch's most demanding row asks for, each in its
    /// own cache bank, then each row's own pass's exit state.
    fn run_span(
        &self,
        lp: &Looped,
        anchor: Tensor,
        rows: &[usize],
        step: &mut Step<'_>,
    ) -> Result<Tensor> {
        let u = &lp.unroll;
        let is_attention = |l: usize| matches!(self.layers[l].mix, LayerImpl::FullAttention(_));
        let order = u.expand(&is_attention);
        let first = (u.start..u.end).find(|&l| is_attention(l));
        let in_span = (u.start..u.end).filter(|&l| is_attention(l)).count();
        let resume = step.kv_layer;
        let tokens = (anchor.dim(0)? * anchor.dim(1)?) as u64;
        let top = rows.iter().copied().max().unwrap_or(1);
        let step_mode = recurrence::step_loop_mode();
        let policy_early_halt = if recurrence::step_observe() {
            crate::policy::active_early_halt_rms()
        } else {
            None
        };
        let adaptive_gate = if let Some(epsilon) = policy_early_halt {
            Some(recurrence::AdaptiveGateConfig {
                epsilon,
                allow_pass0_exit: step_mode == recurrence::LoopMode::Adaptive,
                logit_margin_threshold: None,
                logit_entropy_threshold: None,
            })
        } else if recurrence::step_auto_halt() {
            Some(match step_mode {
                recurrence::LoopMode::Adaptive => recurrence::AdaptiveGateConfig::from_env(),
                recurrence::LoopMode::Fixed => {
                    recurrence::AdaptiveGateConfig::legacy_auto(recurrence::auto_halt_threshold())
                }
            })
        } else {
            None
        };
        let (states, mut trace) = recurrence::run_observed_adaptive(
            Some(&lp.mixer),
            u,
            top,
            anchor,
            adaptive_gate,
            recurrence::step_observe(),
            |call, mut h| {
                if call.first && call.pass > 0 {
                    if let Some(f) = first {
                        let c = u.cache(f, call.pass);
                        step.kv_layer = order.iter().position(|&o| o == c).ok_or_else(|| {
                            hanzo_ml::Error::msg("looped attention layer has no cache")
                        })?;
                    }
                }
                recurrence::WORK.add(
                    if call.pass == 0 {
                        recurrence::Where::Stock
                    } else {
                        recurrence::Where::Extra
                    },
                    self.kind(call.layer),
                    tokens,
                );
                if let Some(ref mapper) = self.mapper {
                    h = mapper.map(h, call.layer)?;
                }
                let h = {
                    let layer = &self.layers[call.layer];
                    step.router_bias = call.bias.map(|b| b.to_device(h.device())).transpose()?;
                    step.active_rows = if call.pass > 0 && rows.iter().any(|&p| p <= call.pass) {
                        Some(rows.iter().map(|&p| p > call.pass).collect())
                    } else {
                        None
                    };
                    let out = layer.forward(call.cache, h, None, step);
                    step.router_bias = None;
                    step.active_rows = None;
                    let (h_out, pend) = out?;
                    crate::models::hyper::flush_pending(h_out, pend)?
                };
                Ok(h)
            },
        )?;
        step.kv_layer = resume + in_span;
        let executed = states.len();
        trace.trained_passes = Some(lp.mixer.trained_passes());
        recurrence::record_step_trace(trace);
        if executed < top {
            let clamped: Vec<usize> = rows.iter().map(|&r| r.min(executed)).collect();
            recurrence::select(&states, &clamped)
        } else {
            recurrence::select(&states, rows)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_inner(
        &self,
        input_ids: &Tensor,
        prior: &[Vec<u32>],
        precomputed_ngram: Option<&Tensor>,
        seqlen_offsets: &[usize],
        context_lens: Vec<(usize, usize)>,
        metadata: Option<(Vec<(Tensor, Tensor)>, &PagedAttentionInputMetadata)>,
        graph_decode: bool,
        scopes: &[crate::memory::RequestMemoryScope],
        pinned_snapshots: &[Option<Arc<crate::memory::OverlaySnapshot>>],
        passes: &[usize],
        adapter_skus: &[Option<String>],
        latent_edits: &[Option<Arc<crate::latent_edit::LatentEditPlan>>],
        latent_edit_recorders: &[Option<Arc<crate::latent_edit::LatentEditReceiptBuilder>>],
    ) -> Result<Tensor> {
        let (b_sz, seq_len) = input_ids.dims2()?;
        // Bounded-memory chunked eager prefill for Unlimited QSA Sliding Window:
        // when eager prompt length exceeds `prefill_chunk`, stream contiguous chunks through all
        // layers (advancing GDN/PLE recurrent states monotonically and updating QSA sliding KV
        // caches in-place), discarding intermediate activations and skipping `lm_head` on chunks
        // that produce no requested logits. This keeps BOTH persistent KV VRAM AND peak temporary
        // prefill activation VRAM strictly O(1) across arbitrarily long single-turn prompts.
        if let Some(sw_cfg) = crate::kv_cache::QsaSlidingWindowConfig::global() {
            let prefill_chunk = sw_cfg.effective_prefill_chunk_tokens();
            if metadata.is_none()
                && self.qsa.is_some()
                && !graph_decode
                && precomputed_ngram.is_none()
                && seq_len > prefill_chunk
                && context_lens.len() == b_sz
                && self.ckpt.lock().expect("ckpt").is_none()
                && self.taps.lock().expect("taps").is_none()
                && self
                    .capture_layer_mids
                    .lock()
                    .expect("capture_layer_mids")
                    .is_none()
                && self.mtp.lock().is_ok_and(|slot| slot.is_none())
                && self.spec_capture.layers_for(b_sz).is_empty()
                && !self.cache.hybrid().records_trail(seq_len)
                && scopes.iter().all(|s| s.session.is_none())
            {
                return self.forward_chunked_qsa_eager_prefill(
                    input_ids,
                    prior,
                    seqlen_offsets,
                    context_lens,
                    prefill_chunk,
                    scopes,
                    pinned_snapshots,
                    passes,
                    adapter_skus,
                    latent_edits,
                    latent_edit_recorders,
                );
            }
        }
        match self.forward_single_chunk(
            input_ids,
            prior,
            precomputed_ngram,
            None,
            seqlen_offsets,
            metadata,
            graph_decode,
            scopes,
            pinned_snapshots,
            passes,
            adapter_skus,
            latent_edits,
            latent_edit_recorders,
            ChunkLogitRequest::Full(context_lens),
        )? {
            ChunkLogitOutput::Full(logits) => Ok(logits),
            ChunkLogitOutput::Skipped | ChunkLogitOutput::PerBatch(_) => {
                hanzo_ml::bail!("unexpected chunk logit mode in unchunked forward_inner")
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_chunked_qsa_eager_prefill(
        &self,
        input_ids: &Tensor,
        prior: &[Vec<u32>],
        seqlen_offsets: &[usize],
        context_lens: Vec<(usize, usize)>,
        prefill_chunk: usize,
        scopes: &[crate::memory::RequestMemoryScope],
        pinned_snapshots: &[Option<Arc<crate::memory::OverlaySnapshot>>],
        passes: &[usize],
        adapter_skus: &[Option<String>],
        latent_edits: &[Option<Arc<crate::latent_edit::LatentEditPlan>>],
        latent_edit_recorders: &[Option<Arc<crate::latent_edit::LatentEditReceiptBuilder>>],
    ) -> Result<Tensor> {
        let (b_sz, seq_len) = input_ids.dims2()?;
        let full_host_ids: Vec<Vec<u32>> = input_ids.to_vec2::<u32>()?;
        let prior_span = self.layers[self.ngram_layer]
            .ngram
            .as_ref()
            .map_or(0, |n| n.prior_len());

        let mut per_batch_logits: Vec<Vec<Tensor>> = vec![Vec::new(); b_sz];
        let mut full_result: Option<Tensor> = None;

        let mut chunk_start = 0usize;
        while chunk_start < seq_len {
            let chunk_end = (chunk_start + prefill_chunk).min(seq_len);
            let chunk_len = chunk_end - chunk_start;
            let chunk_ids = input_ids.narrow(1, chunk_start, chunk_len)?.contiguous()?;
            let chunk_host_ids: Vec<Vec<u32>> = (0..b_sz)
                .map(|b| full_host_ids[b][chunk_start..chunk_end].to_vec())
                .collect();
            let chunk_prior: Vec<Vec<u32>> = if chunk_start == 0 {
                prior.to_vec()
            } else {
                (0..b_sz)
                    .map(|b| {
                        if prior_span == 0 {
                            return Vec::new();
                        }
                        if chunk_start >= prior_span {
                            full_host_ids[b][chunk_start - prior_span..chunk_start].to_vec()
                        } else {
                            let need_from_prior = prior_span - chunk_start;
                            let p = prior.get(b).map(Vec::as_slice).unwrap_or(&[]);
                            let take_from = p.len().saturating_sub(need_from_prior);
                            let mut v = Vec::with_capacity((p.len() - take_from) + chunk_start);
                            v.extend_from_slice(&p[take_from..]);
                            v.extend_from_slice(&full_host_ids[b][..chunk_start]);
                            v
                        }
                    })
                    .collect()
            };
            let chunk_offsets: Vec<usize> =
                seqlen_offsets.iter().map(|&o| o + chunk_start).collect();

            let mut chunk_slices: Vec<Option<(usize, usize)>> = Vec::with_capacity(b_sz);
            let mut any_logits_needed = false;
            let mut all_full_match = true;
            for &(req_start, req_len) in &context_lens {
                let req_end = req_start.saturating_add(req_len);
                let ov_start = req_start.max(chunk_start);
                let ov_end = req_end.min(chunk_end);
                if ov_end > ov_start {
                    any_logits_needed = true;
                    chunk_slices.push(Some((ov_start - chunk_start, ov_end - ov_start)));
                    if ov_start != req_start || ov_end != req_end {
                        all_full_match = false;
                    }
                } else {
                    chunk_slices.push(None);
                    all_full_match = false;
                }
            }

            let logit_req = if !any_logits_needed {
                ChunkLogitRequest::Skip
            } else if all_full_match
                && full_result.is_none()
                && per_batch_logits.iter().all(Vec::is_empty)
            {
                ChunkLogitRequest::Full(
                    chunk_slices
                        .into_iter()
                        .map(|opt| opt.expect("all_full_match guarantees Some"))
                        .collect(),
                )
            } else {
                ChunkLogitRequest::PerBatch(chunk_slices)
            };

            let out = self.forward_single_chunk(
                &chunk_ids,
                &chunk_prior,
                None,
                Some(&chunk_host_ids),
                &chunk_offsets,
                None,
                false,
                scopes,
                pinned_snapshots,
                passes,
                adapter_skus,
                latent_edits,
                latent_edit_recorders,
                logit_req,
            )?;

            match out {
                ChunkLogitOutput::Full(logits) => {
                    full_result = Some(logits);
                }
                ChunkLogitOutput::Skipped => {}
                ChunkLogitOutput::PerBatch(parts) => {
                    for (b, part) in parts.into_iter().enumerate() {
                        if let Some(t) = part {
                            per_batch_logits[b].push(t);
                        }
                    }
                }
            }

            drop(chunk_ids);
            if chunk_end < seq_len {
                // Drain completed chunk work on GPU/Metal before the next chunk allocates so
                // temporary prefill activations are deterministically reclaimed and peak VRAM
                // remains strictly O(prefill_chunk).
                self.device.synchronize()?;
            }
            chunk_start = chunk_end;
        }

        if let Some(logits) = full_result {
            return Ok(logits);
        }

        let mut rows = Vec::with_capacity(b_sz);
        for parts in per_batch_logits {
            if parts.is_empty() {
                hanzo_ml::bail!("chunked QSA eager prefill produced no logits for a batch row");
            }
            if parts.len() == 1 {
                rows.push(parts.into_iter().next().unwrap());
            } else {
                rows.push(Tensor::cat(&parts, 1)?);
            }
        }
        Tensor::cat(&rows, 0)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_single_chunk(
        &self,
        input_ids: &Tensor,
        prior: &[Vec<u32>],
        precomputed_ngram: Option<&Tensor>,
        host_ids_override: Option<&[Vec<u32>]>,
        seqlen_offsets: &[usize],
        metadata: Option<(Vec<(Tensor, Tensor)>, &PagedAttentionInputMetadata)>,
        graph_decode: bool,
        scopes: &[crate::memory::RequestMemoryScope],
        pinned_snapshots: &[Option<Arc<crate::memory::OverlaySnapshot>>],
        passes: &[usize],
        adapter_skus: &[Option<String>],
        latent_edits: &[Option<Arc<crate::latent_edit::LatentEditPlan>>],
        latent_edit_recorders: &[Option<Arc<crate::latent_edit::LatentEditReceiptBuilder>>],
        logit_req: ChunkLogitRequest,
    ) -> Result<ChunkLogitOutput> {
        let (b_sz, seq_len) = input_ids.dims2()?;
        // Pin any SwitchLinear MoE LoRA adapters for the full forward pass (RAII AdapterPin
        // protects resident adapters from LRU eviction while in-flight).
        let mut _adapter_pins: Vec<crate::models::zen7_adapters::AdapterPin> = Vec::new();
        let mut row_adapters: Vec<
            Option<Arc<crate::models::zen7_adapters::LoadedSwitchLinearAdapter>>,
        > = Vec::new();
        if let Some(pool) = self.switch_adapters.as_ref() {
            row_adapters.reserve(b_sz);
            for b in 0..b_sz {
                let req_sku = adapter_skus.get(b).and_then(|s| s.as_deref());
                let mut resolved_pin = None;
                if let Some(s) = req_sku {
                    for cand in crate::models::zen7_adapters::parse_delta_stack_skus(s) {
                        if let Some(pin) = pool.acquire(cand, &self.device, self.dtype)? {
                            resolved_pin = Some(pin);
                            break;
                        }
                    }
                }
                if resolved_pin.is_none() {
                    if let Some(def) = self.default_adapter_sku.as_deref() {
                        resolved_pin = pool.acquire(def, &self.device, self.dtype)?;
                    }
                }
                match resolved_pin {
                    Some(pin) => {
                        row_adapters.push(Some(pin.adapter_arc()));
                        _adapter_pins.push(pin);
                    }
                    None => row_adapters.push(None),
                }
            }
        }
        // Pin any CompressedDeltaBundle dense behavioral / null-space residuals (or ordered
        // `+`-delimited DeltaStack) for the full forward pass using per-sequence SKU routing
        // (falling back to default_delta_sku).
        // When `transient_delta_override` is active (multi-layer MEMIT-AlphaEdit capture), use the
        // isolated transient bundle exclusively so live serving state is never disturbed.
        let mut _delta_pins: Vec<crate::models::zen7_adapters::CompressedDeltaPin> = Vec::new();
        let mut row_deltas: Vec<crate::models::zen7_adapters::RowDeltaStack> = Vec::new();
        let transient_override = self
            .transient_delta_override
            .lock()
            .expect("transient_delta_override")
            .clone();
        if let Some(bundle) = transient_override {
            row_deltas = vec![vec![(bundle, 1.0f32)]; b_sz];
        } else if let Some(pool) = self.compressed_deltas.as_ref() {
            row_deltas.reserve(b_sz);
            for b in 0..b_sz {
                let sku = adapter_skus
                    .get(b)
                    .and_then(|s| s.as_deref())
                    .or(self.default_delta_sku.as_deref());
                let mut stack: crate::models::zen7_adapters::RowDeltaStack = Vec::new();
                if let Some(s) = sku {
                    for cand in crate::models::zen7_adapters::parse_delta_stack_skus(s) {
                        if let Some(pin) = pool.acquire(cand, &self.device)? {
                            stack.push((pin.bundle_arc(), 1.0f32));
                            _delta_pins.push(pin);
                        }
                    }
                }
                row_deltas.push(stack);
            }
        }
        let rows = self.row_passes(passes, b_sz)?;
        let looping = self.looped.as_ref().filter(|_| rows.iter().any(|&p| p > 1));
        let qprof = zen7_prof::enabled() && seq_len == 1;
        let t_total = zen7_prof::begin(qprof, &self.device)?;
        let e = self.tok_embeddings.forward(input_ids)?;

        // Resolve per-sequence `(pinned_snapshot, scope)` pairs into ONE shared OverlaySelection
        // so sparse rows AND low-rank value_proj_delta share identical tenant authorization,
        // top_k_banks, contextual MoDE gains, and MVCC revision per sequence, while explicitly
        // pinned empty snapshots NEVER fall back to live mounted banks.
        //
        // For `graph_decode`, sparse rows were already staged externally and low-rank/contextual
        // banks are excluded from graph capture; pin an explicit empty selection so live mounts
        // after capture can never leak into `forward_with_selection`.
        let session = scopes.iter().find_map(|scope| scope.session.as_ref());
        if session.is_some()
            && (graph_decode
                || b_sz != 1
                || scopes.len() != 1
                || seqlen_offsets.len() != 1
                || precomputed_ngram.is_some()
                || latent_edits.iter().any(Option::is_some)
                || adapter_skus.iter().any(Option::is_some))
        {
            hanzo_ml::bail!("incompatible session memory batch or execution path");
        }
        let overlay_selection = if graph_decode || session.is_some() {
            Some(crate::memory::OverlaySelection::empty_base(b_sz * seq_len))
        } else if let Some(ngram) = self.layers[self.ngram_layer].ngram.as_ref() {
            let hw = ngram.head_width()?;
            crate::memory::OverlaySelection::from_batch(
                ngram.overlay(),
                b_sz,
                seq_len,
                Some(hw),
                Some(&e),
                pinned_snapshots,
                scopes,
            )?
        } else {
            None
        };

        let owned_g;
        let g = match precomputed_ngram {
            Some(g) => g,
            None => {
                let Some(ngram) = self.layers[self.ngram_layer].ngram.as_ref() else {
                    hanzo_ml::bail!("layer {} has no n-gram block", self.ngram_layer);
                };
                let owned_host_ids;
                let host_ids: &[Vec<u32>] = if let Some(pre) = host_ids_override {
                    pre
                } else {
                    owned_host_ids = match metadata
                        .as_ref()
                        .and_then(|(_, meta)| meta.decode_tokens_cpu.as_deref())
                    {
                        Some(toks) if seq_len == 1 && toks.len() == b_sz => {
                            toks.iter().map(|&t| vec![t]).collect()
                        }
                        _ => input_ids.to_vec2::<u32>()?,
                    };
                    &owned_host_ids
                };
                owned_g = ngram.embed_selected(
                    prior,
                    host_ids,
                    e.device(),
                    overlay_selection.as_ref(),
                )?;
                &owned_g
            }
        };
        trace("embed", 0, &e)?;
        trace("ngram-rows", 0, g)?;
        let mut x = expand(&e, self.streams)?;

        let mut hybrid_cache = self.cache.hybrid();
        let trail = hybrid_cache.records_trail(seq_len);
        // On batched CUDA decode graphs (`graph_decode && b_sz > 1`), bind the fixed-address
        // `recurrent_state_indices` Var staged by `CudaDecodeGraphMetadataBuffers` so replays
        // read live slot permutations instead of a stale capture-time allocation.
        let state_indices = if graph_decode && b_sz > 1 {
            metadata
                .as_ref()
                .and_then(|(_, meta)| meta.recurrent_state_indices.as_ref())
                .and_then(|map| {
                    map.get(&self.device.location())
                        .or_else(|| map.values().next())
                })
                .cloned()
                .or_else(|| hybrid_cache.state_indices().cloned())
        } else {
            hybrid_cache.state_indices().cloned()
        };
        let state_indices_host: Option<Vec<u32>> =
            hybrid_cache.state_indices_host().map(|s| s.to_vec());
        let offset = seqlen_offsets.first().copied().unwrap_or(0);
        let slots = || -> Result<PoolSlots<'_>> {
            if b_sz == 1 {
                // One sequence reads its slot on the host, with no device sync (as Qwen3.5).
                let slot = state_indices_host
                    .as_ref()
                    .and_then(|s| s.first().copied())
                    .ok_or_else(|| hanzo_ml::Error::msg("missing host recurrent state index"))?;
                Ok(PoolSlots::One {
                    slot: slot as usize,
                    offset,
                })
            } else {
                PoolSlots::many(state_indices.as_ref(), state_indices_host.as_deref())
            }
        };

        let qsa_sliding_global = crate::kv_cache::QsaSlidingWindowConfig::global();
        let all_attn_indexed = self
            .layers
            .iter()
            .all(|l| !matches!(l.mix, LayerImpl::FullAttention(_)) || l.index.is_some());
        let eager_qsa_sliding_active =
            qsa_sliding_global.is_some() && metadata.is_none() && self.qsa.is_some();
        if qsa_sliding_global.is_some() && metadata.is_some() && self.qsa.is_some() {
            static WARNED_PAGED_QSA_SLIDING: std::sync::Once = std::sync::Once::new();
            WARNED_PAGED_QSA_SLIDING.call_once(|| {
                tracing::warn!(
                    "Unlimited QSA Sliding Window is configured while PagedAttention is active; \
                     falling back to standard paged QSA. Use `--paged-attn off` (default on Metal/CPU) \
                     for O(1) bounded Unlimited QSA Sliding Window."
                );
            });
        }

        let rope_positions = metadata
            .as_ref()
            .and_then(|(_, meta)| meta.rope_positions.as_ref())
            .and_then(|rp| rp.get(&self.device.location()));
        let zero_offsets = vec![0usize; b_sz];
        let cos_sin = if eager_qsa_sliding_active && all_attn_indexed {
            // Each QSA layer computes exact bounded logical RoPE inside `forward_sliding_with_deltas`;
            // avoid evaluating OOD positions when `seqlen_offsets` exceeds `max_position_embeddings`.
            text_mrope(&self.rotary, &self.device, &zero_offsets, 1, e.dtype(), None)?
        } else {
            text_mrope(
                &self.rotary,
                &self.device,
                seqlen_offsets,
                seq_len,
                e.dtype(),
                rope_positions,
            )?
        };

        let batch = self
            .qsa
            .map(|cfg| {
                let policy_top_k = crate::policy::active_qsa_top_k();
                let cfg = match policy_top_k {
                    Some(k) => cfg.with_top_k_override(k),
                    None => cfg,
                };
                if eager_qsa_sliding_active {
                    return qsa::Batch::new(cfg, &zero_offsets, 1, None, &self.device);
                }
                let meta = metadata.as_ref().map(|(_, meta)| *meta);
                if graph_decode && policy_top_k.is_none() {
                    if let Some((qsa_meta, block_size)) =
                        meta.and_then(|m| m.qsa_decode_graph.as_ref().zip(m.block_size))
                    {
                        if b_sz > 1 && qsa_meta.batch_size == b_sz {
                            let group_cos_sin = if let Some(gpos) =
                                qsa_meta.batch_group_start_pos.as_ref().and_then(|map| {
                                    map.get(&self.device.location())
                                        .or_else(|| map.values().next())
                                }) {
                                let p = gpos.reshape((1, 1, b_sz))?;
                                let planes = Tensor::cat(&[&p, &p, &p], 0)?;
                                Some(self.rotary.compute_cos_sin(&planes, e.dtype())?)
                            } else {
                                None
                            };
                            qsa::Batch::decode_batched_graph_with_meta(
                                cfg,
                                seqlen_offsets,
                                qsa_meta,
                                block_size,
                                &self.device,
                                group_cos_sin,
                            )
                        } else {
                            let group_cos_sin = if qsa_meta.closes_group {
                                let step_words = qsa_meta
                                    .step_words
                                    .get(&self.device.location())
                                    .or_else(|| qsa_meta.step_words.values().next())
                                    .ok_or_else(|| {
                                        hanzo_ml::Error::msg(
                                            "QSA graph decode: missing step_words for group RoPE",
                                        )
                                    })?;
                                let p = step_words.narrow(0, 3, 1)?.reshape((1, 1, 1))?;
                                let planes = Tensor::cat(&[&p, &p, &p], 0)?;
                                Some(self.rotary.compute_cos_sin(&planes, e.dtype())?)
                            } else {
                                None
                            };
                            qsa::Batch::decode_single_graph_with_meta(
                                cfg,
                                offset,
                                qsa_meta,
                                block_size,
                                &self.device,
                                group_cos_sin,
                            )
                        }
                    } else if b_sz == 1
                        && offset + 1 <= cfg.width()
                        && (offset + 1) % cfg.ratio() != 0
                    {
                        Ok(qsa::Batch::decode_single_graph(cfg, offset))
                    } else {
                        qsa::Batch::new(cfg, seqlen_offsets, seq_len, meta, &self.device)
                    }
                } else {
                    qsa::Batch::new(cfg, seqlen_offsets, seq_len, meta, &self.device)
                }
            })
            .transpose()?;

        // When QSA handles attention in sparse mode (`batch.is_sparse()`) or via Unlimited QSA
        // Sliding Window, attention builds its own bounded mask and never reads `mask`, so skip
        // materializing the O(seq * kv_len) causal mask.
        let skip_causal_mask =
            (batch.as_ref().is_some_and(qsa::Batch::is_sparse) || eager_qsa_sliding_active)
                && all_attn_indexed;
        let mask = if skip_causal_mask {
            crate::attention::AttentionMask::None
        } else {
            let mask = CausalMasker.make_causal_mask(
                input_ids,
                match metadata.as_ref() {
                    Some(_) => &seqlen_offsets as &dyn PastKvLenCache,
                    None => &*hybrid_cache as &dyn PastKvLenCache,
                },
                self.dtype,
                &CausalMaskConfig::gguf(),
            )?;
            crate::layers_masker::paged_chunk_mask(
                mask,
                metadata.as_ref().map(|(_, meta)| *meta),
                input_ids,
            )?
        };
        let mask = if let Some(ref mapper) = self.mapper {
            DeviceMappedMask::new(mask, &**mapper)?
        } else {
            DeviceMappedMask::from_single(mask)
        };
        // The eager index caches follow the n-gram pool; the paged index entries follow the
        // attention layers' K/V.
        let side = self.cache_layers;
        let index = batch.as_ref().map(|batch| Index {
            batch,
            eager: side + 1,
            paged: self.indexed_layers(),
        });
        let zen8_ttt_active = if eager_qsa_sliding_active {
            match crate::kv_cache::Zen8TttConfig::global() {
                Some(cfg) => {
                    let ov = self.resolve_zen8_ttt_overlay(&cfg)?;
                    Some((cfg, ov))
                }
                None => None,
            }
        } else {
            None
        };
        let mut step = Step {
            cache: &mut *hybrid_cache,
            slots: &slots,
            trail,
            mask: &mask,
            cos_sin: &cos_sin,
            paged: metadata.as_ref(),
            kv_layer: 0,
            ngram: Some(g),
            side,
            index,
            capture_attn_in: None,
            tap_mid: None,
            tap_block: None,
            overlay_selection: overlay_selection.as_ref(),
            router_bias: None,
            adapters: &row_adapters,
            deltas: &row_deltas,
            active_rows: None,
            zen8_ttt: zen8_ttt_active
                .as_ref()
                .map(|(cfg, ov)| (cfg, ov.as_ref())),
        };
        // Hidden-state capture for DFlash/DSpark drafts is single-pass only; looped forwards
        // (`passes > 1`) bypass speculative drafting (`add_request` marks the sequence serial)
        // and skip target hidden capture here instead of failing the request.
        let capture_layers = if looping.is_some() {
            Vec::new()
        } else {
            self.spec_capture.layers_for(b_sz)
        };
        let mut captured: Vec<Option<Tensor>> = vec![None; capture_layers.len()];
        static PROF_ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let prof = *PROF_ENABLED.get_or_init(|| std::env::var_os("HANZO_ZEN6_PROF").is_some())
            && seq_len == 1;
        let mut t_gdn = 0u128;
        let mut t_attn = 0u128;
        let mut t_moe = 0u128;
        let mut t_ngram = 0u128;
        let t_all = if prof {
            let _ = self.device.synchronize();
            Some(std::time::Instant::now())
        } else {
            None
        };
        let mut ckpt = self.ckpt.lock().expect("ckpt").take();
        if ckpt.is_some() && looping.is_some() {
            hanzo_ml::bail!("activation checkpointing does not cover a looped forward");
        }
        if let Some(Ckpt::Backward {
            inputs,
            cotangent,
            vars,
            sink,
        }) = ckpt.as_mut()
        {
            // Every layer starts from a clean state, so each recomputes from the one the pool
            // was reset to; attention layers count only their own cache ordinal.
            let mut g = cotangent.clone();
            for i in (0..self.layers.len()).rev() {
                step.kv_layer = self.layers[..i]
                    .iter()
                    .filter(|l| matches!(l.mix, LayerImpl::FullAttention(_)))
                    .count();
                let xin = hanzo_ml::Var::from_tensor(&inputs[i])?;
                let (y_raw, y_pend) =
                    self.layers[i].forward(i, xin.as_tensor().clone(), None, &mut step)?;
                let y = crate::models::hyper::flush_pending(y_raw, y_pend)?;
                let loss = (y.to_dtype(DType::F64)? * g.to_dtype(DType::F64)?)?.sum_all()?;
                let grads = loss.backward()?;
                for (slot, var) in sink.iter_mut().zip(vars.iter()) {
                    if let Some(gr) = grads.get(var.as_tensor()) {
                        let gr = gr.to_dtype(DType::F32)?;
                        *slot = Some(match slot.take() {
                            Some(s) => (s + gr)?,
                            None => gr,
                        });
                    }
                }
                g = grads
                    .get(xin.as_tensor())
                    .ok_or_else(|| hanzo_ml::Error::msg("a layer has no gradient to its input"))?
                    .clone();
            }
            *self.ckpt.lock().expect("ckpt") = ckpt;
            return Ok(ChunkLogitOutput::Full(Tensor::zeros(
                1,
                DType::F32,
                &self.device,
            )?));
        }
        let mut pending: Option<crate::models::hyper::PendingWrite> = None;
        let mut stock_span_t0: Option<std::time::Instant> = None;
        let stock_span_bounds = if looping.is_none() {
            self.looped
                .as_ref()
                .map(|lp| (lp.unroll.start, lp.unroll.end))
        } else {
            None
        };
        for (i, layer) in self.layers.iter().enumerate() {
            if let Some((span_start, _)) = stock_span_bounds {
                if i == span_start {
                    stock_span_t0 = Some(std::time::Instant::now());
                }
            }
            if let Some(lp) = looping {
                if i == lp.unroll.start {
                    x = crate::models::hyper::flush_pending(x, pending.take())?;
                    x = self.run_span(lp, x, &rows, &mut step)?;
                }
                if (lp.unroll.start..lp.unroll.end).contains(&i) {
                    continue;
                }
            }
            recurrence::WORK.add(
                recurrence::Where::Stock,
                self.kind(i),
                (b_sz * seq_len) as u64,
            );
            if let Some(ref mapper) = self.mapper {
                if mapper
                    .device_for(i, false)
                    .is_some_and(|dev| !dev.same_device(x.device()))
                {
                    x = crate::models::hyper::flush_pending(x, pending.take())?;
                    x = mapper.map(x, i)?;
                }
            }
            // DFlash 2 taps the pre-attention Hyper-Connection block input of layer `l + 1`
            // (`target_layer_ids = [19, 23, 27, 31, 35]` -> layers 20, 24, 28, 32, 36).
            let want_u = !capture_layers.is_empty() && i > 0 && capture_layers.contains(&(i - 1));
            step.capture_attn_in = if want_u { Some(None) } else { None };
            if let Some(Ckpt::Forward { inputs, .. }) = ckpt.as_mut() {
                x = crate::models::hyper::flush_pending(x, pending.take())?;
                inputs.push(x.detach());
            }
            let tapping = self.taps.lock().expect("taps").is_some();
            let capture_mid_layer = self
                .capture_layer_mids
                .lock()
                .expect("capture_layer_mids")
                .as_ref()
                .is_some_and(|(lo, hi, _)| i >= *lo && i <= *hi);
            step.tap_mid = (tapping || capture_mid_layer).then_some(None);
            step.tap_block = tapping.then(BlockTap::default);
            if crate::latent_edit::has_active_edit(
                latent_edits,
                Some(i),
                crate::latent_edit::LatentEditStage::PreLayerInput,
            ) {
                x = crate::models::hyper::flush_pending(x, pending.take())?;
                x = crate::latent_edit::apply_latent_edit_to_hidden(
                    x,
                    latent_edits,
                    latent_edit_recorders,
                    Some(i),
                    crate::latent_edit::LatentEditStage::PreLayerInput,
                    seqlen_offsets,
                )?;
            }
            if prof {
                let is_attn = matches!(layer.mix, LayerImpl::FullAttention(_));
                let has_ng = layer.ngram.is_some();
                let t0 = std::time::Instant::now();
                let (next_x, next_pending) = layer.forward(i, x, pending, &mut step)?;
                x = next_x;
                pending = next_pending;
                let _ = x.device().synchronize();
                let dt = t0.elapsed().as_nanos();
                if has_ng {
                    t_ngram += dt;
                } else if is_attn {
                    t_attn += dt;
                } else {
                    t_gdn += dt;
                }
                let _ = &mut t_moe;
            } else {
                let (next_x, next_pending) = layer.forward(i, x, pending, &mut step)?;
                x = next_x;
                pending = next_pending;
            }
            if want_u {
                if let Some(Some(tapped)) = step.capture_attn_in.take() {
                    let target_id = i - 1;
                    for (slot_idx, &lid) in capture_layers.iter().enumerate() {
                        if lid == target_id {
                            captured[slot_idx] = Some(tapped.clone());
                        }
                    }
                }
            }
            if ckpt.is_some() || tapping || tracing::enabled!(tracing::Level::TRACE) {
                x = crate::models::hyper::flush_pending(x, pending.take())?;
                trace("layer", i, &x)?;
            }
            if ckpt.is_some() {
                x = x.detach();
            }
            if crate::latent_edit::has_active_edit(
                latent_edits,
                Some(i),
                crate::latent_edit::LatentEditStage::PostLayerResidual,
            ) {
                x = crate::models::hyper::flush_pending(x, pending.take())?;
                x = crate::latent_edit::apply_latent_edit_to_hidden(
                    x,
                    latent_edits,
                    latent_edit_recorders,
                    Some(i),
                    crate::latent_edit::LatentEditStage::PostLayerResidual,
                    seqlen_offsets,
                )?;
            }
            let mid = step.tap_mid.take().flatten();
            if capture_mid_layer {
                if let (Some(m), Some((_, _, ref mut vec))) = (
                    mid.as_ref(),
                    self.capture_layer_mids
                        .lock()
                        .expect("capture_layer_mids")
                        .as_mut(),
                ) {
                    vec.push((i, m.detach()));
                }
            }
            let block = step.tap_block.take();
            if let Some(taps) = self.taps.lock().expect("taps").as_mut() {
                taps.mids.extend(mid);
                taps.blocks.extend(block.map(|b| {
                    (
                        b.input.expect("block input"),
                        b.output.expect("block output"),
                        b.probe.expect("block probe"),
                        b.out_probe.expect("block output probe"),
                    )
                }));
                let probe = hanzo_ml::Var::zeros(x.shape(), x.dtype(), x.device())?;
                x = (&x + probe.as_tensor())?;
                taps.layers.push((x.clone(), probe));
            }
            if let Some((_, span_end)) = stock_span_bounds {
                if i + 1 == span_end {
                    if let Some(t0) = stock_span_t0.take() {
                        recurrence::LAP_METRICS.record_laps(1);
                        recurrence::record_step_trace(recurrence::StepLapTrace {
                            passes_requested: 1,
                            passes_executed: 1,
                            halted_early: false,
                            adaptive_mode: recurrence::step_loop_mode()
                                == recurrence::LoopMode::Adaptive,
                            halt_threshold: None,
                            trained_passes: self.looped.as_ref().map(|l| l.mixer.trained_passes()),
                            laps: vec![recurrence::LapStat {
                                pass: 0,
                                delta_rms: None,
                                cosine_sim: None,
                                duration_ms: t0.elapsed().as_secs_f32() * 1000.0,
                            }],
                        });
                    }
                }
            }
            // Metal recycles pooled buffers without a completion check; drain large prefill
            // chunks (`seq_len >= 64`) while keeping small speculative verification blocks
            // (`seq_len = 2..16`) pipelined without 40 host sync bubbles.
            if seq_len >= 64 && x.device().is_metal() {
                x.device().synchronize()?;
            }
        }

        if matches!(logit_req, ChunkLogitRequest::Skip) {
            drop(x);
            drop(pending);
            zen7_prof::end(t_total, &self.device, &zen7_prof::TOTAL_NS)?;
            return Ok(ChunkLogitOutput::Skipped);
        }

        let mut x = x.to_device(&self.device)?;
        let mut pending = match pending {
            Some(p) if !p.y.device().same_device(&self.device) => {
                Some(crate::models::hyper::PendingWrite {
                    y: p.y.to_device(&self.device)?,
                    gate: p.gate.to_device(&self.device)?,
                })
            }
            other => other,
        };
        let t_head0 = if prof {
            let _ = self.device.synchronize();
            Some(std::time::Instant::now())
        } else {
            None
        };
        let t_qprof_head = zen7_prof::begin(qprof, &self.device)?;
        if let Some(Ckpt::Forward { last, .. }) = ckpt.as_mut() {
            x = crate::models::hyper::flush_pending(x, pending.take())?;
            let v = hanzo_ml::Var::from_tensor(&x)?;
            x = v.as_tensor().clone();
            *last = Some(v);
        }
        if ckpt.is_some() {
            *self.ckpt.lock().expect("ckpt") = ckpt.take();
        }
        let (h, x_final) = if x.track_op() {
            let x_flushed = crate::models::hyper::flush_pending(x, pending)?;
            let h = self.head.mix(&self.head.norm(&x_flushed)?)?;
            (h, x_flushed)
        } else {
            self.head.mix_from_x_deferred(x, pending)?
        };
        if let ChunkLogitRequest::Full(ref context_lens) = logit_req {
            self.observe(input_ids, &x_final, seqlen_offsets, context_lens)?;
        }
        if !capture_layers.is_empty() {
            let last_layer = self.layers.len().saturating_sub(1);
            for (slot_idx, &lid) in capture_layers.iter().enumerate() {
                if lid == last_layer && captured[slot_idx].is_none() {
                    captured[slot_idx] = Some(h.clone());
                }
            }
            let captured_tensors: Vec<Tensor> = captured
                .into_iter()
                .enumerate()
                .map(|(idx, opt)| {
                    opt.ok_or_else(|| {
                        hanzo_ml::Error::Msg(format!(
                            "zen6 speculative capture missed layer {}",
                            capture_layers[idx]
                        ))
                    })
                })
                .collect::<Result<_>>()?;
            let start_pos = seqlen_offsets.first().copied().unwrap_or(0);
            self.spec_capture.fold(start_pos, captured_tensors)?;
        }
        trace("head", 0, &h)?;
        if let Some(taps) = self.taps.lock().expect("taps").as_mut() {
            taps.head = Some(h.clone());
        }
        let h = if crate::latent_edit::has_active_edit(
            latent_edits,
            None,
            crate::latent_edit::LatentEditStage::FinalNorm,
        ) {
            crate::latent_edit::apply_latent_edit_to_hidden(
                h,
                latent_edits,
                latent_edit_recorders,
                None,
                crate::latent_edit::LatentEditStage::FinalNorm,
                seqlen_offsets,
            )?
        } else {
            h
        };
        let out = match logit_req {
            ChunkLogitRequest::Full(context_lens) => {
                if let Some(memory) = session {
                    memory.advance(&h, seqlen_offsets[0], &context_lens)?;
                }
                let h = extract_logits(&h, context_lens)?;
                let h = match session {
                    Some(memory) => memory.read(h)?,
                    None => h,
                };
                let logits = self.output.forward(&h.contiguous()?)?;
                trace("logits", 0, &logits)?;
                ChunkLogitOutput::Full(logits)
            }
            ChunkLogitRequest::PerBatch(slices) => {
                let mut parts = Vec::with_capacity(slices.len());
                for (b, slice) in slices.into_iter().enumerate() {
                    if let Some((start, len)) = slice {
                        let hb = h.narrow(0, b, 1)?.narrow(1, start, len)?.contiguous()?;
                        parts.push(Some(self.output.forward(&hb)?));
                    } else {
                        parts.push(None);
                    }
                }
                ChunkLogitOutput::PerBatch(parts)
            }
            ChunkLogitRequest::Skip => unreachable!("Skip handled before head"),
        };
        zen7_prof::end(t_qprof_head, &self.device, &zen7_prof::HEAD_NS)?;
        zen7_prof::end(t_total, &self.device, &zen7_prof::TOTAL_NS)?;
        if qprof {
            zen7_prof::maybe_dump();
        }
        if let (Some(ta), Some(th)) = (t_all, t_head0) {
            let _ = self.device.synchronize();
            let head_ms = th.elapsed().as_secs_f64() * 1e3;
            let total_ms = ta.elapsed().as_secs_f64() * 1e3;
            eprintln!(
                "[ZEN6_PROF seq=1] total={total_ms:.2}ms (gdn29={:.2}ms attn10={:.2}ms ng1={:.2}ms head+lm={head_ms:.2}ms)",
                t_gdn as f64 / 1e6,
                t_attn as f64 / 1e6,
                t_ngram as f64 / 1e6,
            );
        }
        Ok(out)
    }
}

enum ChunkLogitRequest {
    Full(Vec<(usize, usize)>),
    Skip,
    PerBatch(Vec<Option<(usize, usize)>>),
}

enum ChunkLogitOutput {
    Full(Tensor),
    Skipped,
    PerBatch(Vec<Option<Tensor>>),
}

impl crate::pipeline::IsqModel for ModelWeights {
    fn get_layers(
        &mut self,
    ) -> (
        Vec<(&mut Arc<dyn QuantMethod>, Option<usize>)>,
        &dyn DeviceMapper,
    ) {
        let mapper = self.mapper.as_deref().expect("a device mapper");
        (Vec::new(), mapper)
    }

    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        Vec::new()
    }
}

impl crate::amoe::AnyMoeBaseModelMixin for ModelWeights {}

impl crate::speculative::SpeculativeTargetMixin for ModelWeights {
    fn request_speculative_capture(&self, request: crate::speculative::CaptureRequest) {
        self.spec_capture.request(request);
    }

    fn note_speculative_forward(&self, seq_ids: &[usize]) {
        self.spec_capture.note_forward(seq_ids);
        self.note_forward(seq_ids);
    }

    fn speculative_shared_heads(&self) -> Option<crate::speculative::SpeculativeSharedHeads> {
        Some(self.shared_heads())
    }

    fn speculative_target_hidden_layers(
        &self,
        rows: &[(usize, usize)],
    ) -> Result<Option<crate::speculative::HiddenWindow>> {
        if rows.is_empty() {
            return Ok(None);
        }
        Ok(self.spec_capture.hiddens())
    }
}

impl crate::pipeline::NormalModel for ModelWeights {
    fn recurrence(&self) -> Option<Limits> {
        self.looped.as_ref().map(|l| l.limits)
    }
    fn recurrence_trained_passes(&self) -> Option<usize> {
        self.looped.as_ref().map(|l| l.mixer.trained_passes())
    }
    fn recurrence_span_layers(&self) -> Option<usize> {
        self.looped.as_ref().map(|l| l.mixer.span_layers())
    }
    fn recurrence_abandon_layer(&self, keep_passes: usize) -> Option<usize> {
        self.recurrence_abandon_layer(keep_passes)
    }
    fn recurrence_required_recurrent_pools(&self, passes: usize) -> Option<usize> {
        self.recurrence_required_recurrent_pools(passes)
    }
    fn supports_session_memory(&self) -> bool {
        true
    }
    fn latent_edit_capabilities(
        &self,
        _device: &Device,
    ) -> crate::latent_edit::LatentEditCapabilities {
        ModelWeights::latent_edit_capabilities(self)
    }
    fn forward(
        &self,
        input_ids: &Tensor,
        ctx: &mut crate::pipeline::ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        let metadata = ctx.paged_metadata();
        self.forward_with_batch_memory_adapters_and_latent_edits(
            input_ids,
            ctx.prior(),
            ctx.seqlen_offsets(),
            ctx.context_lens_vec(),
            metadata,
            ctx.memory_scopes(),
            ctx.memory_snapshots(),
            ctx.passes(),
            ctx.adapter_skus(),
            ctx.latent_edits(),
            ctx.latent_edit_recorders(),
        )
    }
    fn register_switch_linear_adapter(
        &mut self,
        spec: crate::models::zen7_adapters::SwitchLinearAdapterSpec,
    ) -> anyhow::Result<()> {
        ModelWeights::register_switch_linear_adapter(self, spec)
    }
    fn set_default_switch_linear_adapter(&mut self, sku: String) {
        ModelWeights::set_default_switch_linear_adapter(self, sku);
    }
    fn has_switch_linear_adapter(&self, sku: &str) -> bool {
        ModelWeights::has_switch_linear_adapter(self, sku)
    }
    fn has_default_switch_linear_adapter(&self) -> bool {
        ModelWeights::has_default_switch_linear_adapter(self)
    }
    fn register_compressed_delta_bundle(
        &mut self,
        spec: crate::models::zen7_adapters::CompressedDeltaSpec,
    ) -> anyhow::Result<()> {
        ModelWeights::register_compressed_delta_bundle(self, spec)
    }
    fn unmount_compressed_delta_bundle(&mut self, sku: &str) -> bool {
        ModelWeights::unmount_compressed_delta_bundle(self, sku)
    }
    fn set_default_compressed_delta_bundle(&mut self, sku: Option<String>) {
        ModelWeights::set_default_compressed_delta_bundle(self, sku);
    }
    fn has_compressed_delta_bundle(&self, sku: &str) -> bool {
        ModelWeights::has_compressed_delta_bundle(self, sku)
    }
    fn compressed_delta_resident_bytes(&self) -> usize {
        ModelWeights::compressed_delta_resident_bytes(self)
    }
    fn compile_tier2_alphaedit(
        &self,
        tokenizer: &tokenizers::Tokenizer,
        chat_template: Option<&crate::pipeline::chat_template::ChatTemplate>,
        spec: &crate::models::zen7_tier2::InProcessTier2CompileSpec,
    ) -> anyhow::Result<crate::models::zen7_tier2::Tier2AlphaEditReport> {
        crate::models::zen7_tier2::compile_tier2_in_process_with_template(
            self,
            tokenizer,
            chat_template,
            spec,
        )
        .map_err(|e| anyhow::anyhow!("in-process Tier 2 AlphaEdit compile failed: {e}"))
    }
    fn evaluate_tier2_delta(
        &self,
        tokenizer: &tokenizers::Tokenizer,
        chat_template: Option<&crate::pipeline::chat_template::ChatTemplate>,
        spec: &crate::models::zen7_tier2::Tier2DeltaEvalSpec,
    ) -> anyhow::Result<crate::models::zen7_tier2::Tier2DeltaEvalReport> {
        crate::models::zen7_tier2::evaluate_tier2_delta_in_process(
            self,
            tokenizer,
            chat_template,
            spec,
        )
        .map_err(|e| anyhow::anyhow!("in-process Tier 2 delta evaluation failed: {e}"))
    }
    fn has_default_compressed_delta_bundle(&self) -> bool {
        ModelWeights::has_default_compressed_delta_bundle(self)
    }
    fn compressed_delta_cache_tag(&self, sku: Option<&str>) -> Option<String> {
        ModelWeights::compressed_delta_cache_tag(self, sku)
    }
    fn memory_overlay_snapshot(
        &self,
    ) -> hanzo_ml::Result<Option<Arc<crate::memory::OverlaySnapshot>>> {
        ModelWeights::memory_overlay_snapshot(self)
    }
    fn memory_overlay_handle(&self) -> Option<crate::memory::LiveMemoryOverlayHandle> {
        ModelWeights::memory_overlay_handle(self)
    }
    fn set_speculative_capture_paused(&self, paused: bool) {
        self.spec_capture.set_forward_paused(paused);
    }
    fn is_speculative_capture_paused(&self) -> bool {
        self.spec_capture.is_forward_paused()
    }
    fn xlora_forward(
        &self,
        _input_ids: &Tensor,
        _input_ids_full: &Tensor,
        _seqlen_offsets: &[usize],
        _seqlen_offsets_full: &[usize],
        _no_kv_cache: bool,
        _non_granular_state: &Option<crate::xlora_models::NonGranularState>,
        _context_lens: Vec<(usize, usize)>,
        _position_ids: Vec<usize>,
        _flash_params: &crate::pipeline::text_models_inputs_processor::FlashParams,
        _flash_params_full: &crate::pipeline::text_models_inputs_processor::FlashParams,
    ) -> Result<Tensor> {
        hanzo_ml::bail!("zen6 does not support X-LoRA")
    }
    fn cache(&self) -> &EitherCache {
        &self.cache
    }
    fn cache_mut(&mut self) -> &mut EitherCache {
        &mut self.cache
    }
    fn device(&self) -> &Device {
        &self.device
    }
    fn is_xlora(&self) -> bool {
        false
    }
    fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }
    fn config(&self) -> &crate::paged_attention::ModelConfigMetadata {
        self.meta.as_ref().expect("a safetensors zen6").inner()
    }
    fn supports_qsa_sliding_window(&self) -> bool {
        self.has_qsa()
    }
    #[cfg(any(feature = "cuda", feature = "metal"))]
    fn supports_cuda_decode_graphs(&self) -> bool {
        #[cfg(feature = "cuda")]
        {
            crate::pipeline::cuda_graph::zen6_cuda_decode_graphs_enabled()
        }
        #[cfg(not(feature = "cuda"))]
        {
            false
        }
    }
    #[cfg(feature = "cuda")]
    fn can_use_cuda_decode_graph(&self, seqlen_offsets: &[usize]) -> bool {
        self.can_use_decode_graph(seqlen_offsets)
    }
    #[cfg(feature = "cuda")]
    fn cuda_decode_graph_single_seq_only(&self) -> bool {
        false
    }
    #[cfg(feature = "cuda")]
    fn active_recurrent_slot(&self) -> Option<usize> {
        self.active_recurrent_slot()
    }
    #[cfg(feature = "cuda")]
    fn active_recurrent_state_indices(&self) -> Option<Tensor> {
        self.active_recurrent_state_indices()
    }
    #[cfg(feature = "cuda")]
    fn recurrent_pool_generation(&self) -> u64 {
        self.recurrent_pool_generation()
    }
    #[cfg(feature = "cuda")]
    fn effective_decode_passes(&self, passes: &[usize]) -> usize {
        self.effective_decode_passes(passes)
    }
    #[cfg(feature = "cuda")]
    fn qsa_decode_graph_config(&self) -> Option<crate::models::qsa::Config> {
        self.qsa_config()
    }
    #[cfg(feature = "cuda")]
    fn compute_decode_ngram_embed(
        &self,
        prior: &[Vec<u32>],
        input_ids: &Tensor,
        host_tokens: Option<&[u32]>,
        snapshot: Option<&Arc<crate::memory::OverlaySnapshot>>,
        scope: &crate::memory::RequestMemoryScope,
    ) -> Result<Option<Tensor>> {
        Ok(Some(self.compute_decode_ngram_embed_pinned_with_host(
            prior,
            input_ids,
            host_tokens,
            snapshot,
            scope,
        )?))
    }
    #[cfg(feature = "cuda")]
    fn decode_graph_ineligible_reason(
        &self,
        seqlen_offsets: &[usize],
    ) -> Option<crate::models::zen7_telemetry::DecodeGraphFallbackReason> {
        self.decode_graph_ineligible_reason(seqlen_offsets)
    }
    #[cfg(feature = "cuda")]
    fn pin_decode_personalization(
        &self,
        adapter_skus: &[Option<String>],
    ) -> Result<crate::models::zen7_adapters::Zen7PersonalizationPin> {
        self.pin_decode_personalization(adapter_skus)
    }
    #[cfg(feature = "cuda")]
    fn forward_decode_graph(
        &self,
        input_ids: &Tensor,
        ngram_embed: Option<&Tensor>,
        ctx: &mut crate::pipeline::ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        if let Some(embed) = ngram_embed {
            self.forward_decode_graph_with_passes_and_adapters(
                input_ids,
                embed,
                ctx.seqlen_offsets(),
                ctx.context_lens_vec(),
                ctx.paged_metadata(),
                ctx.passes(),
                ctx.adapter_skus(),
            )
        } else {
            self.forward_with_batch_memory_and_adapters(
                input_ids,
                ctx.prior(),
                ctx.seqlen_offsets(),
                ctx.context_lens_vec(),
                ctx.paged_metadata(),
                ctx.memory_scopes(),
                ctx.memory_snapshots(),
                ctx.passes(),
                ctx.adapter_skus(),
            )
        }
    }
    #[cfg(feature = "cuda")]
    fn advance_hybrid_seqlen_offset(&self, seqlen_offsets: &[usize], passes: usize) {
        self.advance_hybrid_seqlen_offset(seqlen_offsets, passes);
    }
    fn model_config(&self) -> Arc<dyn crate::paged_attention::ModelConfigLike + Send + Sync> {
        Arc::new(self.meta.clone().expect("a safetensors zen6"))
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::collections::HashMap;
    use std::io::Cursor;

    use hanzo_ml::quantized::{gguf_file, GgmlDType, QTensor};
    use rand::{rngs::StdRng, Rng, SeedableRng};

    use super::*;
    use crate::device_map::DummyDeviceMapper;
    use crate::utils::model_config::FromGGUF;

    // A tiny zen6: 4 layers (three gated delta-nets, then attention), 2 streams, and the
    // n-gram block at layer 1 with a hand-sized hash (order 3, two heads per order). The attention
    // layer's indexer keeps 2 groups of 4 tokens, a width of 11.
    const VOCAB: usize = 24;
    // Hidden and FFN widths are Q8_0 blocks (32): expert banks are quantized, as in real files.
    const HIDDEN: usize = 32;
    const STREAMS: usize = 2;
    const RANK: usize = 4;
    const HEADS: usize = 2;
    const HEAD_DIM: usize = 8;
    const GDN_V_HEADS: usize = 2;
    const GDN_DIM: usize = 4;
    const CONV: usize = 4;
    const EXPERTS: usize = 4;
    const FFN: usize = 32;
    const ROW: usize = 2;
    const EOS: u32 = 9;
    const MULT: [u64; 3] = [3, 5, 7];
    const INDEX_HEADS: usize = 2;
    const INDEX_DIM: usize = 12;
    const SIZE: [u64; 4] = [11, 13, 17, 19];
    const OFFSET: [u64; 4] = [0, 11, 24, 41];

    fn metadata() -> HashMap<String, gguf_file::Value> {
        use gguf_file::Value::{Array, F32, I32, U32, U64};
        // Value types as the real file stores them: INT32 arrays, u32 scalars, u64 hash tables.
        let i32s = |v: &[i32]| Array(v.iter().map(|&x| I32(x)).collect());
        let u64s = |v: &[u64]| Array(v.iter().map(|&x| U64(x)).collect());
        let n = |x: usize| U32(x as u32);
        [
            ("attention.head_count", n(HEADS)),
            ("attention.head_count_kv", n(1)),
            ("attention.key_length", n(HEAD_DIM)),
            ("attention.value_length", n(HEAD_DIM)),
            ("attention.layer_norm_rms_epsilon", F32(1e-6)),
            ("attention.indexer.head_count", n(INDEX_HEADS)),
            ("attention.indexer.key_length", n(INDEX_DIM)),
            ("attention.indexer.top_k", n(8)),
            ("attention.compress_ratios", i32s(&[0, 0, 0, 4])),
            ("block_count", n(4)),
            ("context_length", n(64)),
            ("embedding_length", n(HIDDEN)),
            ("full_attention_interval", n(4)),
            ("rope.dimension_count", n(4)),
            ("rope.dimension_sections", i32s(&[1, 1, 0, 0])),
            ("rope.freq_base", F32(10_000.0)),
            ("ssm.conv_kernel", n(CONV)),
            ("ssm.state_size", n(GDN_DIM)),
            ("ssm.group_count", n(1)),
            ("ssm.time_step_rank", n(GDN_V_HEADS)),
            ("ssm.inner_size", n(GDN_V_HEADS * GDN_DIM)),
            ("expert_count", n(EXPERTS)),
            ("expert_used_count", n(2)),
            ("expert_feed_forward_length", n(FFN)),
            ("hyper_connection.count", n(STREAMS)),
            ("ple.layers", i32s(&[1])),
            ("ple.ngram_size", n(MULT.len())),
            ("ple.heads_per_ngram", n(2)),
            ("ple.eos_token_id", U32(EOS)),
            ("ple.layer_multipliers", u64s(&MULT)),
            ("ple.head_offsets", u64s(&OFFSET)),
            ("ple.head_vocab_sizes", u64s(&SIZE)),
        ]
        .into_iter()
        .map(|(k, v)| (format!("{ARCH}.{k}"), v))
        .collect()
    }

    /// Every tensor the loader reads, in torch layout, seeded. Norm-like vectors sit near 1.
    fn tensors() -> Vec<(String, Vec<usize>)> {
        let c = STREAMS * HIDDEN;
        let width = SIZE.len() * ROW;
        let rows = (OFFSET[3] + SIZE[3]) as usize;
        let conv_dim = 2 * GDN_DIM + GDN_V_HEADS * GDN_DIM;
        let mut t: Vec<(String, Vec<usize>)> = vec![
            ("token_embd".into(), vec![VOCAB, HIDDEN]),
            ("output".into(), vec![VOCAB, HIDDEN]),
            ("output_hc_norm".into(), vec![c]),
            ("output_hc_down".into(), vec![RANK, c]),
            ("output_hc_up".into(), vec![c, RANK]),
            ("per_layer_token_embd".into(), vec![rows, ROW]),
            ("blk.1.ple_key".into(), vec![c, width]),
            ("blk.1.ple_value".into(), vec![HIDDEN, width]),
            ("blk.1.ple_norm_query".into(), vec![c]),
            ("blk.1.ple_norm_key".into(), vec![c]),
            ("blk.1.ple_norm_conv".into(), vec![c]),
            ("blk.1.ple_conv1d".into(), vec![c, CONV]),
        ];
        for i in 0..4 {
            let b = |name: &str, shape: &[usize]| (format!("blk.{i}.{name}"), shape.to_vec());
            for hc in ["hc_attn", "hc_ffn"] {
                t.push(b(&format!("{hc}_norm"), &[c]));
                t.push(b(&format!("{hc}_down"), &[RANK, c]));
                t.push(b(&format!("{hc}_up"), &[c, RANK]));
                t.push(b(&format!("{hc}_inject"), &[STREAMS, c]));
            }
            if i == 3 {
                t.push(b("attn_q", &[2 * HEADS * HEAD_DIM, HIDDEN]));
                t.push(b("attn_k", &[HEAD_DIM, HIDDEN]));
                t.push(b("attn_v", &[HEAD_DIM, HIDDEN]));
                t.push(b("attn_output", &[HIDDEN, HEADS * HEAD_DIM]));
                t.push(b("attn_q_norm", &[HEAD_DIM]));
                t.push(b("attn_k_norm", &[HEAD_DIM]));
                t.push(b("indexer.q_proj", &[INDEX_HEADS * INDEX_DIM, HIDDEN]));
                t.push(b("indexer.k_proj", &[INDEX_DIM, HIDDEN]));
                t.push(b("indexer.q_norm", &[INDEX_DIM]));
                t.push(b("indexer.k_norm", &[INDEX_DIM]));
            } else {
                t.push(b("attn_qkv", &[conv_dim, HIDDEN]));
                t.push(b("attn_gate", &[GDN_V_HEADS * GDN_DIM, HIDDEN]));
                t.push(b("ssm_beta", &[GDN_V_HEADS, HIDDEN]));
                t.push(b("ssm_alpha", &[GDN_V_HEADS, HIDDEN]));
                t.push(b("ssm_out", &[HIDDEN, GDN_V_HEADS * GDN_DIM]));
                t.push(b("ssm_conv1d", &[conv_dim, CONV]));
                t.push((format!("blk.{i}.ssm_dt.bias"), vec![GDN_V_HEADS]));
                t.push((format!("blk.{i}.ssm_a"), vec![GDN_V_HEADS]));
                t.push(b("ssm_norm", &[GDN_DIM]));
            }
            t.push(b("ffn_gate_inp", &[EXPERTS, HIDDEN]));
            t.push(b("ffn_gate_exps", &[EXPERTS, FFN, HIDDEN]));
            t.push(b("ffn_up_exps", &[EXPERTS, FFN, HIDDEN]));
            t.push(b("ffn_down_exps", &[EXPERTS, HIDDEN, FFN]));
            t.push(b("ffn_gate_inp_shexp", &[HIDDEN]));
            t.push(b("ffn_gate_shexp", &[FFN, HIDDEN]));
            t.push(b("ffn_up_shexp", &[FFN, HIDDEN]));
            t.push(b("ffn_down_shexp", &[HIDDEN, FFN]));
        }
        t
    }

    /// The fixture's GGUF bytes. `ssm_a` is negative (the file stores -exp(A_log)); vectors named
    /// as norms sit near 1; everything else is uniform around 0.
    pub(crate) fn gguf(seed: u64) -> Result<Vec<u8>> {
        let mut rng = StdRng::seed_from_u64(seed);
        let quantized = tensors()
            .into_iter()
            .map(|(name, shape)| {
                let n: usize = shape.iter().product();
                let (lo, hi) = if name.ends_with("ssm_a") {
                    (-1.0, -0.2)
                } else if shape.len() == 1 && !name.contains("dt.bias") && !name.ends_with("shexp")
                {
                    (0.7, 1.3)
                } else {
                    (-0.5, 0.5)
                };
                let data: Vec<f32> = (0..n).map(|_| rng.random_range(lo..hi)).collect();
                let t = Tensor::from_vec(data, shape, &Device::Cpu)?;
                let key = if name.ends_with(".bias") || name.ends_with("ssm_a") {
                    name
                } else {
                    format!("{name}.weight")
                };
                // The indexed MoE matmul runs on quantized banks only.
                let dtype = if key.contains("_exps.") {
                    GgmlDType::Q8_0
                } else {
                    GgmlDType::F32
                };
                Ok((key, QTensor::quantize(&t, dtype)?))
            })
            .collect::<Result<Vec<_>>>()?;
        let arch = gguf_file::Value::String(ARCH.into());
        let md = metadata();
        let mut kv: Vec<(&str, &gguf_file::Value)> = vec![("general.architecture", &arch)];
        kv.extend(md.iter().map(|(k, v)| (k.as_str(), v)));
        let named: Vec<(&str, &QTensor)> = quantized.iter().map(|(n, t)| (n.as_str(), t)).collect();
        let mut file = Cursor::new(Vec::new());
        gguf_file::write(&mut file, &kv, &named)?;
        Ok(file.into_inner())
    }

    /// A model loaded from `bytes`, its cache holding one sequence at slot 0; `yarn` extends its
    /// context by that factor as the serve flag does.
    fn model_with(bytes: &[u8], yarn: Option<f32>) -> Result<ModelWeights> {
        let mut file = Cursor::new(bytes.to_vec());
        let mut readers = [&mut file];
        let mut ct = Content::from_readers(&mut readers)?;
        if let Some(factor) = yarn {
            ct.extend_context(factor).map_err(hanzo_ml::Error::msg)?;
        }
        let model = ModelWeights::from_gguf(
            ct,
            &Device::Cpu,
            Box::new(DummyDeviceMapper {
                nm_device: Device::Cpu,
            }),
            AttentionImplementation::Eager,
            DType::F32,
        )?;
        {
            let mut cache = model.cache.hybrid();
            let slot = cache.allocate_seq().expect("a free recurrent slot") as u32;
            cache.set_state_indices(Some(Tensor::new(&[slot], &Device::Cpu)?));
            cache.set_state_indices_host(Some(vec![slot]));
        }
        Ok(model)
    }

    pub(crate) fn model(bytes: &[u8]) -> Result<ModelWeights> {
        model_with(bytes, None)
    }

    /// Logits of the last token after feeding `toks` in chunks of the given lengths.
    fn last_logits(bytes: &[u8], toks: &[u32], chunks: &[usize]) -> Result<Vec<f32>> {
        let model = model(bytes)?;
        let (mut at, mut logits) = (0, None);
        for &len in chunks {
            let ids = Tensor::new(&toks[at..at + len], &Device::Cpu)?.unsqueeze(0)?;
            let prior = vec![toks[at.saturating_sub(2)..at].to_vec()];
            logits = Some(model.forward(&ids, &prior, &[at], vec![(len - 1, 1)], None)?);
            at += len;
        }
        logits
            .expect("at least one chunk")
            .flatten_all()?
            .to_vec1::<f32>()
    }

    // The EOS token (9) sits mid-sequence, so the hash's segment rule is crossed on the way.
    const TOKS: [u32; 7] = [1, 5, EOS, 3, 7, 2, 11];

    #[test]
    fn loads_and_yields_finite_logits() -> Result<()> {
        let bytes = gguf(7)?;
        let logits = last_logits(&bytes, &TOKS, &[TOKS.len()])?;
        assert_eq!(logits.len(), VOCAB);
        assert!(logits.iter().all(|x| x.is_finite()), "{logits:?}");
        // The context is the file's; YaRN multiplies it.
        assert_eq!(model(&bytes)?.max_seq_len, 64);
        assert_eq!(model_with(&bytes, Some(4.0))?.max_seq_len, 256);
        // The budget is the indexer's, reported whatever the context.
        assert_eq!(model(&bytes)?.indexer_budget, 8);
        Ok(())
    }

    /// The serve flag declares the keys a YaRN conversion carries, and the model reads them as
    /// M-RoPE YaRN: rotations counted over four times the original context.
    #[test]
    fn yarn_reads_rope_scaling() -> Result<()> {
        let bytes = gguf(7)?;
        let mut file = Cursor::new(bytes);
        let mut readers = [&mut file];
        let mut ct = Content::from_readers(&mut readers)?;
        let md = |ct: &Content<'_, Cursor<Vec<u8>>>| {
            yarn(
                &ContentMetadata {
                    path_prefix: ARCH,
                    metadata: ct.get_metadata(),
                },
                64,
            )
        };
        assert_eq!(md(&ct)?, None);
        ct.extend_context(4.0).map_err(hanzo_ml::Error::msg)?;
        let want = Yarn {
            factor: 4.0,
            length: 256,
            beta_fast: 32.0,
            beta_slow: 1.0,
        };
        assert_eq!(md(&ct)?, Some(want));
        assert_eq!(want.context(), 256);
        Ok(())
    }

    /// The paged cache holds the attention layer's K/V and, after the decoder depth, its index
    /// entry: one head of the indexer's width, on the device of the layer that reads it.
    #[test]
    fn paged_cache_holds_the_index() -> Result<()> {
        use crate::paged_attention::ModelConfigLike;
        use crate::utils::gguf_metadata::ContentConfig;
        let mut file = Cursor::new(gguf(7)?);
        let mut readers = [&mut file];
        let ct = Content::from_readers(&mut readers)?;
        let cfg = ContentConfig::from(&ct);
        assert_eq!(cfg.kv_layers(), vec![3, 4 + 3]);
        let spec = |l: usize| {
            (
                cfg.num_kv_heads_for_layer(l),
                cfg.k_head_dim_for_layer(l),
                cfg.v_head_dim_for_layer(l),
                cfg.kv_reader(l),
            )
        };
        assert_eq!(spec(3), (1, HEAD_DIM, HEAD_DIM, Some(3)));
        assert_eq!(spec(7), (1, INDEX_DIM, INDEX_DIM, Some(3)));
        assert_eq!(
            cfg.kv_cache_elements_per_token(),
            2 * HEAD_DIM + 2 * INDEX_DIM
        );
        Ok(())
    }

    /// 40 tokens, past the indexer's width of 11: most queries drop groups.
    fn long() -> Vec<u32> {
        (0..40u32).map(|i| (i * 7 + i / 5) % VOCAB as u32).collect()
    }

    /// Past the indexer's width the forward selects, and one pass, chunks that split groups and
    /// cross the width, and token-at-a-time steps still carry the same state: the index's closed
    /// groups and open-group raw keys as well as everything above. Every run selects the same
    /// tokens and attends them through the same masked attention, so they agree to float noise; an
    /// index carried wrongly moves a selection and misses by orders of magnitude.
    #[test]
    fn sparse_forwards_match_one_pass() -> Result<()> {
        let bytes = gguf(13)?;
        let toks = long();
        let whole = last_logits(&bytes, &toks, &[toks.len()])?;
        let runs: [&[usize]; 4] = [&[13, 27], &[11, 1, 1, 9, 18], &[2, 10, 28], &[12; 3]];
        for chunks in runs {
            let chunks: Vec<usize> = if chunks.iter().sum::<usize>() == toks.len() {
                chunks.to_vec()
            } else {
                chunks
                    .iter()
                    .copied()
                    .chain(std::iter::repeat_n(1, 4))
                    .collect()
            };
            let got = last_logits(&bytes, &toks, &chunks)?;
            let worst = got
                .iter()
                .zip(&whole)
                .map(|(a, b)| (a - b).abs() / (1.0 + b.abs()))
                .fold(0f32, f32::max);
            assert!(
                worst <= 1e-5,
                "chunks {chunks:?}: worst relative error {worst:e}"
            );
        }
        Ok(())
    }

    // One pass, chunks, and a token at a time carry the same state through every cache: the
    // n-gram history and its hash prior, the delta-net pools, and attention's KV. Prefill chunks
    // agree to float noise. A single-token forward takes the quantized decode kernels, whose
    // rounding differs from prefill's, so runs with such steps get a looser bound; a state carried
    // wrongly misses either by orders of magnitude.
    #[test]
    fn chunked_and_stepped_forwards_match_one_pass() -> Result<()> {
        let bytes = gguf(11)?;
        let whole = last_logits(&bytes, &TOKS, &[TOKS.len()])?;
        let runs: [(&[usize], f32); 5] = [
            (&[3, 4], 1e-5),
            (&[2, 2, 3], 1e-5),
            (&[2, 1, 4], 2e-3),
            (&[6, 1], 2e-3),
            (&[1; 7], 2e-3),
        ];
        for (chunks, bound) in runs {
            let got = last_logits(&bytes, &TOKS, chunks)?;
            let worst = got
                .iter()
                .zip(&whole)
                .map(|(a, b)| (a - b).abs() / (1.0 + b.abs()))
                .fold(0f32, f32::max);
            assert!(
                worst <= bound,
                "chunks {chunks:?}: worst relative error {worst:e}"
            );
        }
        Ok(())
    }

    // ---------------------------------------------------------------------------------------
    // The safetensors constructor
    // ---------------------------------------------------------------------------------------

    use crate::models::zen6::manifest;
    use crate::models::zen6::tests::{
        assert_close, config, fixture, gpu, rows, snapshot, tiny_checkpoint, tiny_config,
        vb as snapshot_vb, weights, Recorder, Tol, CHUNKS,
    };

    pub(crate) fn tiny_model(
        dev: &Device,
        dtype: DType,
    ) -> Result<(
        ModelWeights,
        std::collections::BTreeSet<String>,
        tempfile::TempDir,
    )> {
        let dir = tempfile::tempdir().map_err(hanzo_ml::Error::msg)?;
        let files = tiny_checkpoint(dir.path())?;
        let (vb, names) = Recorder::over(&files, dtype, dev)?;
        let model = ModelWeights::new(
            &tiny_config(),
            vb,
            &files,
            Box::new(DummyDeviceMapper {
                nm_device: dev.clone(),
            }),
            AttentionImplementation::Eager,
            dtype,
        )?;
        {
            let mut cache = model.cache.hybrid();
            let slot = cache.allocate_seq().expect("a free recurrent slot") as u32;
            cache.set_state_indices(Some(Tensor::new(&[slot], dev)?));
            cache.set_state_indices_host(Some(vec![slot]));
        }
        let read = names.lock().unwrap().clone();
        Ok((model, read, dir))
    }

    /// The loader reads exactly the manifest, apart from the table the n-gram block maps itself.
    #[test]
    fn loader_takes_the_manifest() -> Result<()> {
        let mut devs = vec![Device::Cpu];
        if let Ok(d) = Device::new_cuda(0) {
            devs.push(d);
        }
        for dev in devs {
            let (_, read, _dir) = tiny_model(&dev, DType::BF16)?;
            let want: std::collections::BTreeSet<String> = manifest(&tiny_config().text_config)?
                .into_iter()
                .map(|e| e.name)
                .filter(|n| !n.contains(".shard_") && !n.ends_with("ngram_embedding.weight_scale"))
                .collect();
            let missing: Vec<_> = want.difference(&read).collect();
            let extra: Vec<_> = read.difference(&want).collect();
            assert!(
                missing.is_empty() && extra.is_empty(),
                "{dev:?}: missing {missing:?}, extra {extra:?}"
            );
        }
        Ok(())
    }

    fn tiny_last_logits(toks: &[u32], chunks: &[usize], dtype: DType) -> Result<Vec<f32>> {
        let (model, _, _dir) = tiny_model(&Device::Cpu, dtype)?;
        let (mut at, mut logits) = (0, None);
        for &len in chunks {
            let ids = Tensor::new(&toks[at..at + len], &Device::Cpu)?.unsqueeze(0)?;
            let prior = vec![toks[at.saturating_sub(2)..at].to_vec()];
            logits = Some(model.forward(&ids, &prior, &[at], vec![(len - 1, 1)], None)?);
            at += len;
        }
        logits
            .expect("a chunk")
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()
    }

    /// Chunks and single steps carry every cache of the safetensors model as one pass does.
    #[test]
    fn tiny_chunked_matches_one_pass() -> Result<()> {
        const T: [u32; 7] = [1, 5, 9, 3, 7, 2, 11];
        let whole = tiny_last_logits(&T, &[T.len()], DType::F32)?;
        assert!(whole.iter().all(|v| v.is_finite()));
        let runs: [(&[usize], f32); 4] = [
            (&[3, 4], 1e-5),
            (&[2, 2, 3], 1e-5),
            (&[6, 1], 2e-3),
            (&[1; 7], 2e-3),
        ];
        for (chunks, bound) in runs {
            let got = tiny_last_logits(&T, chunks, DType::F32)?;
            let worst = got
                .iter()
                .zip(&whole)
                .map(|(a, b)| (a - b).abs() / (1.0 + b.abs()))
                .fold(0f32, f32::max);
            assert!(
                worst <= bound,
                "chunks {chunks:?}: worst relative error {worst:e}"
            );
        }
        Ok(())
    }

    /// The worst error between `loss`'s gradient and central differences, probing three entries of
    /// each variable, relative to that variable's RMS gradient.
    fn fd_worst(
        loss: &dyn Fn() -> Result<Tensor>,
        vars: &[(String, &hanzo_ml::Var)],
        eps: f32,
    ) -> Result<f64> {
        let grads = loss()?.backward()?;
        let mut worst = 0f64;
        for (key, var) in vars {
            let g = grads
                .get(var.as_tensor())
                .ok_or_else(|| hanzo_ml::Error::msg(format!("{key} has no gradient")))?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let vals = var.as_tensor().flatten_all()?.to_vec1::<f32>()?;
            let scale =
                (g.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>() / g.len() as f64).sqrt();
            assert!(scale > 0.0, "{key} has an all-zero gradient");
            for i in [0, vals.len() / 2, vals.len() - 1] {
                let set = |d: f32| -> Result<()> {
                    let mut v = vals.clone();
                    v[i] += d;
                    var.set(&Tensor::from_vec(
                        v,
                        var.shape().clone(),
                        var.as_tensor().device(),
                    )?)
                };
                set(eps)?;
                let up = loss()?.to_scalar::<f64>()?;
                set(-eps)?;
                let down = loss()?.to_scalar::<f64>()?;
                set(0.0)?;
                let fd = (up - down) / (2.0 * f64::from(eps));
                let g = f64::from(g[i]);
                let err = (g - fd).abs() / (scale + fd.abs());
                eprintln!("FD {key}[{i}] analytic {g} fd {fd} err {err:e}");
                worst = worst.max(err);
            }
        }
        Ok(worst)
    }

    /// The worst error between each variable's gradient norm and the central difference of `loss`
    /// along the gradient's own direction, relative to that norm. One step moves the whole
    /// variable, so the signal clears F32 rounding that single entries cannot.
    fn fd_along_gradient(
        loss: &dyn Fn() -> Result<Tensor>,
        vars: &[(String, &hanzo_ml::Var)],
    ) -> Result<f64> {
        let grads = loss()?.backward()?;
        let mut worst = 0f64;
        for (key, var) in vars {
            let g = grads
                .get(var.as_tensor())
                .ok_or_else(|| hanzo_ml::Error::msg(format!("{key} has no gradient")))?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let norm = g.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
            assert!(norm > 0.0, "{key} has an all-zero gradient");
            let vals = var.as_tensor().flatten_all()?.to_vec1::<f32>()?;
            let size = vals
                .iter()
                .map(|x| f64::from(*x).powi(2))
                .sum::<f64>()
                .sqrt();
            let step = (0.004 * size).max(1e-3);
            let at = |sign: f64| -> Result<f64> {
                let v: Vec<f32> = vals
                    .iter()
                    .zip(&g)
                    .map(|(v, g)| v + (sign * step * f64::from(*g) / norm) as f32)
                    .collect();
                var.set(&Tensor::from_vec(
                    v,
                    var.shape().clone(),
                    var.as_tensor().device(),
                )?)?;
                loss()?.to_scalar::<f64>()
            };
            let (up, down) = (at(1.0)?, at(-1.0)?);
            var.set(&Tensor::from_vec(
                vals,
                var.shape().clone(),
                var.as_tensor().device(),
            )?)?;
            let fd = (up - down) / (2.0 * step);
            let err = (norm - fd).abs() / norm;
            eprintln!("DIR {key} analytic {norm} fd {fd} err {err:e}");
            worst = worst.max(err);
        }
        Ok(worst)
    }

    /// `sum(out * r)` for a fixed random `r`: a loss whose gradient is O(1) everywhere, so central
    /// differences in F32 stay well above rounding noise.
    fn probe_loss(out: &Tensor, r: &Tensor) -> Result<Tensor> {
        out.to_dtype(DType::F64)?.mul(r)?.sum_all()
    }

    fn probe_vector(like: &Tensor) -> Result<Tensor> {
        seeded(like.dims(), 1.0, 7, like.device())
    }

    /// Normal values from a fixed seed, so every run differentiates the same function.
    fn seeded(shape: &[usize], std: f64, seed: u64, dev: &Device) -> Result<Tensor> {
        use rand::{rngs::StdRng, Rng, SeedableRng};
        let mut rng = StdRng::seed_from_u64(seed);
        let n: usize = shape.iter().product();
        // Box-Muller from two uniforms
        let v: Vec<f64> = (0..n)
            .map(|_| {
                let (u, w): (f64, f64) = (rng.random_range(1e-12..1.0), rng.random_range(0.0..1.0));
                std * (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * w).cos()
            })
            .collect();
        Tensor::from_vec(v, shape, dev)
    }

    /// Fixed A and B on every module, so each gradient is live and every run is the same function.
    fn seed_adapter(adapter: &crate::models::zen7_lora::Adapter, dev: &Device) -> Result<()> {
        for (i, f) in adapter.modules.values().enumerate() {
            let cpu = Device::Cpu;
            let b = seeded(f.b.dims(), 0.02, 100 + i as u64, &cpu)?
                .to_dtype(DType::F32)?
                .to_device(dev)?;
            f.b.set(&b)?;
            let a = seeded(f.a.dims(), 0.06, 1000 + i as u64, &cpu)?
                .to_dtype(DType::F32)?
                .to_device(dev)?;
            f.a.set(&a)?;
        }
        Ok(())
    }

    const FD_TOLERANCE: f64 = 2e-2;

    /// Adapters over `layers` of the tiny model, B randomised so every gradient is live, and the
    /// worst finite-difference error of the mean squared logits.
    fn adapter_fd(layers: std::ops::RangeInclusive<usize>) -> Result<f64> {
        use crate::models::zen7_lora::{LoraSpec, Training};
        let dev = Device::Cpu;
        let spec = LoraSpec {
            rank: 2,
            alpha: 4.0,
            layers,
            attention: true,
            shared: true,
            routed: true,
        };
        let train = Training::new(spec, tiny_config().text().num_experts, dev.clone()).exact();
        let (model, _, _dir) = train.load(|| tiny_model(&dev, DType::F32))?;
        let adapter = train.adapter();
        assert!(!adapter.modules.is_empty());
        seed_adapter(&adapter, &dev)?;
        let toks = [1u32, 5, 9, 3, 7, 2, 11];
        let ids = Tensor::new(&toks[..], &dev)?.unsqueeze(0)?;
        let r = probe_vector(&model.forward_train(&ids)?)?;
        let loss = || -> Result<Tensor> { probe_loss(&model.forward_train(&ids)?, &r) };
        let (l0, l1) = (loss()?.to_scalar::<f64>()?, loss()?.to_scalar::<f64>()?);
        assert!(
            (l0 - l1).abs() <= 1e-4 * l0.abs(),
            "forward is not repeatable: {l0} then {l1}"
        );
        let mut vars = Vec::new();
        for (key, f) in &adapter.modules {
            vars.push((format!("{key}.a"), &f.a));
            vars.push((format!("{key}.b"), &f.b));
        }
        fd_along_gradient(&loss, &vars)
    }

    /// d(loss)/d(factors) through the whole serving forward against central differences.
    #[test]
    fn lora_gradients_match_finite_differences_through_the_model() -> Result<()> {
        let worst = adapter_fd(0..=3)?;
        assert!(worst < FD_TOLERANCE, "worst relative error {worst:e}");
        Ok(())
    }

    /// One layer's adapters at a time, so a wrong backward names the layer (and block) that owns it.
    #[test]
    fn lora_gradients_match_finite_differences_per_layer() -> Result<()> {
        for layer in 0..=3 {
            let worst = adapter_fd(layer..=layer)?;
            eprintln!("layer {layer} worst {worst:e}");
            assert!(worst < FD_TOLERANCE, "layer {layer}: worst {worst:e}");
        }
        Ok(())
    }

    /// The tiny model built under a training scope that adapts nothing: frozen bases that still
    /// pass gradients to their inputs.
    fn frozen_model(dev: &Device) -> Result<(ModelWeights, tempfile::TempDir)> {
        use crate::models::zen7_lora::{LoraSpec, Training};
        let spec = LoraSpec {
            rank: 1,
            alpha: 1.0,
            layers: 99..=99,
            attention: false,
            shared: false,
            routed: false,
        };
        let train = Training::new(spec, tiny_config().text().num_experts, dev.clone()).exact();
        let (model, _, dir) = train.load(|| tiny_model(dev, DType::F32))?;
        Ok((model, dir))
    }

    fn block_input(dev: &Device, seq: usize) -> Result<hanzo_ml::Var> {
        hanzo_ml::Var::from_tensor(&seeded(&[1, seq, 256], 0.5, 3, dev)?.to_dtype(DType::F32)?)
    }

    /// The delta-net block's gradient to its input, over a sequence long enough for the chunked
    /// scan, and a carried state equal to one pass.
    #[test]
    fn gdn_block_gradient_and_state_across_chunks() -> Result<()> {
        let dev = Device::Cpu;
        let (model, _dir) = frozen_model(&dev)?;
        let LayerImpl::LinearAttention(gdn) = &model.layers[0].mix else {
            hanzo_ml::bail!("layer 0 is not a delta-net");
        };
        let seq = 70;
        let x = block_input(&dev, seq)?;
        let run = |x: &Tensor| -> Result<Tensor> { gdn.forward(x, &mut gdn.fresh_cache(&dev)?) };
        let whole = run(x.as_tensor())?;
        let mut cache = gdn.fresh_cache(&dev)?;
        let head = gdn.forward(&x.as_tensor().narrow(1, 0, 40)?.contiguous()?, &mut cache)?;
        let tail = gdn.forward(&x.as_tensor().narrow(1, 40, 30)?.contiguous()?, &mut cache)?;
        let split = Tensor::cat(&[head, tail], 1)?;
        let drift = (&whole - split)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(
            drift < 1e-4,
            "carried state drifts from one pass by {drift}"
        );
        let r = probe_vector(&whole)?;
        let loss = || -> Result<Tensor> { probe_loss(&run(x.as_tensor())?, &r) };
        let worst = fd_worst(&loss, &[("gdn.x".into(), &x)], 1e-2)?;
        assert!(worst < FD_TOLERANCE, "worst relative error {worst:e}");
        Ok(())
    }

    /// The routed and shared experts' gradient to their input and the router's top-k selection.
    #[test]
    fn moe_block_gradient_to_input() -> Result<()> {
        let dev = Device::Cpu;
        let (model, _dir) = frozen_model(&dev)?;
        let x = block_input(&dev, 7)?;
        let moe = &model.layers[0].moe;
        let r = probe_vector(&moe.forward(x.as_tensor())?)?;
        let loss = || -> Result<Tensor> { probe_loss(&moe.forward(x.as_tensor())?, &r) };
        let worst = fd_worst(&loss, &[("moe.x".into(), &x)], 1e-2)?;
        assert!(worst < FD_TOLERANCE, "worst relative error {worst:e}");
        Ok(())
    }

    /// The router's top-k selection and the gradient through the renormalized weights, against a
    /// float64 softmax/top-k over the same logits.
    #[test]
    fn router_selection_and_gradient_match_float64() -> Result<()> {
        let dev = Device::Cpu;
        let (model, _dir) = frozen_model(&dev)?;
        let moe = &model.layers[0].moe;
        let (t, e, k) = (9usize, 8usize, 2usize);
        let z = seeded(&[t, e], 1.5, 5, &dev)?;
        let rows: Vec<Vec<f64>> = z.to_vec2::<f64>()?;
        let r = seeded(&[t, k], 1.0, 9, &dev)?;
        let rr: Vec<Vec<f64>> = r.to_vec2::<f64>()?;

        // Reference: softmax, top k by probability (ties to the lower index), renormalize.
        let weights = |row: &[f64], pick: &[usize]| -> Vec<f64> {
            let m = row.iter().cloned().fold(f64::MIN, f64::max);
            let p: Vec<f64> = row.iter().map(|v| (v - m).exp()).collect();
            let sum: f64 = p.iter().sum();
            let top: Vec<f64> = pick.iter().map(|&i| p[i] / sum).collect();
            let norm: f64 = top.iter().sum();
            top.iter().map(|v| v / norm).collect()
        };
        let select = |row: &[f64]| -> Vec<usize> {
            let mut order: Vec<usize> = (0..row.len()).collect();
            order.sort_by(|&a, &b| row[b].partial_cmp(&row[a]).unwrap().then(a.cmp(&b)));
            order.truncate(k);
            order
        };

        let zv = hanzo_ml::Var::from_tensor(&z.to_dtype(DType::F32)?)?;
        let (ids, w) = moe.route(zv.as_tensor())?;
        let ids = ids.to_vec2::<u32>()?;
        let wv = w.to_vec2::<f32>()?;
        let mut picks = Vec::new();
        for (i, row) in rows.iter().enumerate() {
            let pick = select(row);
            let got: Vec<usize> = ids[i].iter().map(|&v| v as usize).collect();
            assert_eq!(got, pick, "row {i} selects {got:?}, expected {pick:?}");
            let want = weights(row, &pick);
            for (a, b) in wv[i].iter().zip(&want) {
                assert!((*a as f64 - b).abs() < 1e-6, "row {i} weight {a} vs {b}");
            }
            picks.push(pick);
        }

        let grads = probe_loss(&w, &r)?.backward()?;
        let got = grads
            .get(zv.as_tensor())
            .expect("router gradient")
            .to_vec2::<f32>()?;
        // Float64 central differences with the selection held fixed.
        let mut worst = 0f64;
        let mut rms = 0f64;
        for i in 0..t {
            for j in 0..e {
                let f = |d: f64| -> f64 {
                    let mut row = rows[i].clone();
                    row[j] += d;
                    weights(&row, &picks[i])
                        .iter()
                        .zip(&rr[i])
                        .map(|(a, b)| a * b)
                        .sum()
                };
                let h = 1e-6;
                let fd = (f(h) - f(-h)) / (2.0 * h);
                worst = worst.max((got[i][j] as f64 - fd).abs());
                rms += fd * fd;
            }
        }
        let rms = (rms / (t * e) as f64).sqrt();
        assert!(
            worst / rms < 1e-5,
            "router gradient differs by {:e} of its rms",
            worst / rms
        );
        Ok(())
    }

    /// Adapter gradients with the base quantized (activations quantized in the forward, the
    /// backward reading the dequantized weight) against the same adapters over the dense
    /// dequantized base. Returns each module's cosine and relative difference.
    fn straight_through_vs_dense() -> Result<Vec<(String, f64, f64)>> {
        use crate::models::zen7_lora::{LoraSpec, Training};
        let dev = Device::Cpu;
        let spec = || LoraSpec {
            rank: 2,
            alpha: 4.0,
            layers: 0..=3,
            attention: true,
            shared: true,
            routed: true,
        };
        let experts = tiny_config().text().num_experts;
        let ids = Tensor::new(&[1u32, 5, 9, 3, 7, 2, 11], &dev)?.unsqueeze(0)?;
        let mut out = Vec::new();
        let mut grads_of = Vec::new();
        let mut probe = None;
        for exact in [true, false] {
            let train = Training::new(spec(), experts, dev.clone());
            let train = if exact { train.exact() } else { train };
            let (model, _, _dir) = train.load(|| tiny_model(&dev, DType::F32))?;
            let adapter = train.adapter();
            seed_adapter(&adapter, &dev)?;
            let logits = model.forward_train(&ids)?;
            let r = probe.get_or_insert_with(|| probe_vector(&logits).expect("probe"));
            let g = probe_loss(&logits, r)?.backward()?;
            let mut v = Vec::new();
            for (key, f) in &adapter.modules {
                for (n, var) in [("a", &f.a), ("b", &f.b)] {
                    let t = g.get(var.as_tensor()).expect("adapter gradient");
                    v.push((format!("{key}.{n}"), t.flatten_all()?.to_vec1::<f32>()?));
                }
            }
            grads_of.push(v);
        }
        for ((name, d), (_, q)) in grads_of[0].iter().zip(&grads_of[1]) {
            let dot: f64 = d
                .iter()
                .zip(q)
                .map(|(a, b)| (*a as f64) * (*b as f64))
                .sum();
            let nd: f64 = d.iter().map(|a| (*a as f64).powi(2)).sum::<f64>().sqrt();
            let nq: f64 = q.iter().map(|a| (*a as f64).powi(2)).sum::<f64>().sqrt();
            let diff: f64 = d
                .iter()
                .zip(q)
                .map(|(a, b)| ((*a - *b) as f64).powi(2))
                .sum::<f64>()
                .sqrt();
            out.push((name.clone(), dot / (nd * nq), diff / nd));
        }
        Ok(out)
    }

    #[test]
    fn straight_through_gradient_follows_the_dense_base() -> Result<()> {
        let rows = straight_through_vs_dense()?;
        assert!(!rows.is_empty());
        // The forward quantizes activations, so the gradient is an estimate of the dense one:
        // its direction must hold (measured: worst cosine 0.926, mean 0.977, noisiest at layer 0
        // where error has crossed every later layer).
        let worst = rows.iter().map(|r| r.1).fold(1.0, f64::min);
        let mean = rows.iter().map(|r| r.1).sum::<f64>() / rows.len() as f64;
        assert!(worst > 0.9, "worst cosine {worst}");
        assert!(mean > 0.96, "mean cosine {mean}");
        Ok(())
    }

    fn train_config(total: usize) -> crate::models::zen7_train::Config {
        use crate::models::zen7_train::{Config, Schedule};
        Config {
            schedule: Schedule {
                peak: 5e-3,
                floor: 5e-4,
                warmup: 2,
                total,
            },
            clip: 1.0,
            weight_decay: 0.0,
            checkpoint: false,
        }
    }

    fn examples() -> Vec<crate::models::zen7_train::Example> {
        use crate::models::zen7_train::Example;
        vec![
            Example::from_turns(&[(vec![1, 5, 9], false), (vec![3, 7, 2], true)]),
            Example::from_turns(&[(vec![4, 8], false), (vec![6, 10, 12, 14], true)]),
            Example::from_turns(&[(vec![2, 3, 5, 7], false), (vec![11], true)]),
        ]
    }

    fn lora_spec(layers: std::ops::RangeInclusive<usize>) -> crate::models::zen7_lora::LoraSpec {
        crate::models::zen7_lora::LoraSpec {
            rank: 2,
            alpha: 4.0,
            layers,
            attention: true,
            shared: true,
            routed: true,
        }
    }

    fn flat(v: &[hanzo_ml::Var]) -> Result<Vec<Vec<f32>>> {
        v.iter()
            .map(|v| v.flatten_all()?.to_vec1::<f32>())
            .collect()
    }

    /// Accumulating one example at a time is the gradient of the summed loss.
    #[test]
    fn accumulation_equals_the_gradient_of_the_summed_loss() -> Result<()> {
        use crate::models::zen7_lora::Training;
        use crate::models::zen7_train::{sft_loss, Trainer};
        let dev = Device::Cpu;
        let train = Training::new(
            lora_spec(0..=3),
            tiny_config().text().num_experts,
            dev.clone(),
        )
        .exact();
        let (model, _, _dir) = train.load(|| tiny_model(&dev, DType::F32))?;
        let adapter = train.adapter();
        seed_adapter(&adapter, &dev)?;
        let trainer = Trainer::new(&model, adapter.clone(), train_config(10))?;
        let batch = examples();
        let (loss, accumulated) = trainer.accumulate(&batch)?;

        let mut whole: Option<Tensor> = None;
        for ex in &batch {
            let ids = Tensor::new(ex.ids.as_slice(), &dev)?.unsqueeze(0)?;
            let l = sft_loss(&model.forward_train(&ids)?, ex)?;
            whole = Some(match whole {
                Some(w) => (w + l)?,
                None => l,
            });
        }
        let whole = whole.expect("a loss");
        assert!((whole.to_scalar::<f32>()? as f64 - loss).abs() < 1e-3 * loss.abs());
        let grads = whole.backward()?;
        let mut worst = 0f32;
        for (var, got) in adapter.params().iter().zip(&accumulated) {
            let want = grads.get(var.as_tensor()).expect("a gradient");
            let rms = want
                .sqr()?
                .mean_all()?
                .sqrt()?
                .to_scalar::<f32>()?
                .max(1e-12);
            worst = worst.max((want - got)?.abs()?.max_all()?.to_scalar::<f32>()? / rms);
        }
        assert!(
            worst < 1e-4,
            "accumulated gradient differs by {worst:e} of its rms"
        );
        Ok(())
    }

    /// Recomputing each layer in the backward pass gives the gradients of keeping every graph.
    #[test]
    fn checkpointed_gradients_equal_the_plain_ones() -> Result<()> {
        use crate::models::zen7_lora::Training;
        use crate::models::zen7_train::Trainer;
        let dev = Device::Cpu;
        let mut got = Vec::new();
        for checkpoint in [false, true] {
            let train = Training::new(
                lora_spec(0..=3),
                tiny_config().text().num_experts,
                dev.clone(),
            )
            .exact();
            let (model, _, _dir) = train.load(|| tiny_model(&dev, DType::F32))?;
            let adapter = train.adapter();
            seed_adapter(&adapter, &dev)?;
            let mut config = train_config(10);
            config.checkpoint = checkpoint;
            let trainer = Trainer::new(&model, adapter, config)?;
            let (loss, g) = trainer.accumulate(&examples())?;
            got.push((loss, g));
        }
        let (l0, g0) = &got[0];
        let (l1, g1) = &got[1];
        assert!((l0 - l1).abs() < 1e-5 * l0.abs(), "loss {l0} vs {l1}");
        let mut worst = 0f32;
        for (a, b) in g0.iter().zip(g1) {
            let rms = a.sqr()?.mean_all()?.sqrt()?.to_scalar::<f32>()?.max(1e-12);
            worst = worst.max((a - b)?.abs()?.max_all()?.to_scalar::<f32>()? / rms);
        }
        eprintln!("CKPT worst {worst:e} of rms");
        assert!(
            worst < 1e-4,
            "checkpointed gradients differ by {worst:e} of rms"
        );
        Ok(())
    }

    /// A trainable model with the loop attached computes what the plain one does, with the loop
    /// off (one pass) and on (three): zero adapters add exactly zero.
    #[test]
    fn training_hooks_leave_the_looped_forward_unchanged() -> Result<()> {
        use crate::models::zen7_lora::Training;
        for passes in [1usize, 3] {
            let limits = Limits { default: 1, max: 3 };
            let (plain, _d) = looped_model(DType::F32, limits, false)?;
            let want = passes_logits(&plain, &LOOP_TOKS, &[7], &[passes])?;
            let train = Training::new(
                lora_spec(0..=3),
                tiny_config().text().num_experts,
                Device::Cpu,
            );
            let (hooked, _d2) = train.load(|| looped_model(DType::F32, limits, false))?;
            assert!(!train.adapter().modules.is_empty());
            let got = passes_logits(&hooked, &LOOP_TOKS, &[7], &[passes])?;
            assert_eq!(got, want, "passes {passes}");
        }
        Ok(())
    }

    /// A trained routed-expert adapter, saved and mounted through the per-request adapter path
    /// over the shared compressed base, computes what the same adapter computes while training.
    #[test]
    fn trained_adapter_mounts_and_matches_the_adapter_applied_forward() -> Result<()> {
        use crate::models::zen7_adapters::SwitchLinearAdapterSpec;
        use crate::models::zen7_lora::{Adapter, LoraSpec, Training};
        use crate::models::zen7_train::Trainer;
        let dev = Device::Cpu;
        let spec = LoraSpec {
            rank: 2,
            alpha: 4.0,
            layers: 0..=3,
            attention: false,
            shared: false,
            routed: true,
        };
        let train = Training::new(spec, tiny_config().text().num_experts, dev.clone());
        let (trained, _, _src) = train.load(|| tiny_model(&dev, DType::F32))?;
        let adapter = train.adapter();
        seed_adapter(&adapter, &dev)?;
        let mut trainer = Trainer::new(&trained, adapter.clone(), train_config(6))?;
        for _ in 0..3 {
            trainer.train_step(&examples())?;
        }
        let dir = tempfile::tempdir().map_err(hanzo_ml::Error::msg)?;
        adapter.save(dir.path(), "tiny")?;

        // The training model computes with the factors the file holds.
        let reloaded = Adapter::load(dir.path(), &dev)?;
        for (key, f) in &adapter.modules {
            f.a.set(reloaded.modules[key].a.as_tensor())?;
            f.b.set(reloaded.modules[key].b.as_tensor())?;
        }
        let toks = [1u32, 5, 9, 3, 7, 2, 11];
        let ids = Tensor::new(&toks[..], &dev)?.unsqueeze(0)?;
        let want = trained
            .forward_train(&ids)?
            .narrow(1, toks.len() - 1, 1)?
            .flatten_all()?
            .to_vec1::<f32>()?;

        let (mut served, _, _d) = tiny_model(&dev, DType::F32)?;
        served
            .register_switch_linear_adapter(
                SwitchLinearAdapterSpec::from_path("zen7-test", dir.path())
                    .map_err(|e| hanzo_ml::Error::msg(e.to_string()))?,
            )
            .map_err(|e| hanzo_ml::Error::msg(e.to_string()))?;
        let run = |sku: Option<&str>| -> Result<Vec<f32>> {
            served.reset_single_slot_cache()?;
            served
                .forward_with_batch_memory_and_adapters(
                    &ids,
                    &[Vec::new()],
                    &[0],
                    vec![(toks.len() - 1, 1)],
                    None,
                    &[crate::memory::RequestMemoryScope::all()],
                    &[],
                    &[],
                    &[sku.map(str::to_string)],
                )?
                .flatten_all()?
                .to_vec1::<f32>()
        };
        let mounted = run(Some("zen7-test"))?;
        let bare = run(None)?;
        let rms = (want.iter().map(|v| v * v).sum::<f32>() / want.len() as f32).sqrt();
        let diff = |a: &[f32], b: &[f32]| {
            a.iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0f32, f32::max)
                / rms
        };
        let (d_mount, d_bare) = (diff(&mounted, &want), diff(&bare, &want));
        eprintln!("MOUNT vs training {d_mount:e}; no adapter vs training {d_bare:e}");
        assert!(
            d_bare > 10.0 * d_mount,
            "the adapter must matter: {d_bare} vs {d_mount}"
        );
        assert!(
            d_mount < 1e-3,
            "mounted forward differs by {d_mount:e} of rms"
        );
        Ok(())
    }

    /// Loss falls, and only the adapted modules (inside the layer mask) hold factors that move.
    #[test]
    fn training_lowers_the_loss_inside_the_layer_mask() -> Result<()> {
        use crate::models::zen7_lora::Training;
        use crate::models::zen7_train::Trainer;
        let dev = Device::Cpu;
        let train = Training::new(
            lora_spec(1..=2),
            tiny_config().text().num_experts,
            dev.clone(),
        );
        let (model, _, _dir) = train.load(|| tiny_model(&dev, DType::F32))?;
        let adapter = train.adapter();
        assert!(!adapter.modules.is_empty());
        for key in adapter.modules.keys() {
            let layer: usize = key.split('.').nth(1).unwrap().parse().unwrap();
            assert!((1..=2).contains(&layer), "{key} is outside the mask");
        }
        seed_adapter(&adapter, &dev)?;
        let before = flat(&adapter.params())?;
        let mut trainer = Trainer::new(&model, adapter.clone(), train_config(40))?;
        let batch = examples();
        let first = trainer.train_step(&batch)?;
        let mut last = first;
        for _ in 1..40 {
            last = trainer.train_step(&batch)?;
        }
        eprintln!("TRAIN loss {} -> {}", first.loss, last.loss);
        assert!(
            last.loss < 0.5 * first.loss,
            "loss {} did not fall from {}",
            last.loss,
            first.loss
        );
        let after = flat(&adapter.params())?;
        let moved = before.iter().zip(&after).filter(|(b, a)| b != a).count();
        assert_eq!(moved, after.len(), "every masked factor moves");
        Ok(())
    }

    /// A checkpoint restores the master factors and the step exactly.
    #[test]
    fn checkpoint_restores_the_master_factors() -> Result<()> {
        use crate::models::zen7_lora::Training;
        use crate::models::zen7_train::Trainer;
        let dev = Device::Cpu;
        let train = Training::new(
            lora_spec(0..=3),
            tiny_config().text().num_experts,
            dev.clone(),
        );
        let (model, _, _dir) = train.load(|| tiny_model(&dev, DType::F32))?;
        let adapter = train.adapter();
        seed_adapter(&adapter, &dev)?;
        let mut trainer = Trainer::new(&model, adapter.clone(), train_config(10))?;
        trainer.train_step(&examples())?;
        trainer.train_step(&examples())?;
        let dir = tempfile::tempdir().map_err(hanzo_ml::Error::msg)?;
        trainer.checkpoint(dir.path())?;
        let saved = flat(&adapter.params())?;
        trainer.train_step(&examples())?;
        assert_eq!(trainer.step_count(), 3);
        trainer.resume(dir.path())?;
        assert_eq!(trainer.step_count(), 2);
        assert_eq!(saved, flat(&adapter.params())?);
        Ok(())
    }

    /// Adapter gradients with the base computing in BF16 against F32, factors F32 in both.
    #[test]
    fn bf16_compute_gradients_track_f32() -> Result<()> {
        use crate::models::zen7_lora::Training;
        use crate::models::zen7_train::Trainer;
        let dev = Device::Cpu;
        let mut grads = Vec::new();
        for dtype in [DType::F32, DType::BF16] {
            let train = Training::new(
                lora_spec(0..=3),
                tiny_config().text().num_experts,
                dev.clone(),
            );
            let (model, _, _dir) = train.load(|| tiny_model(&dev, dtype))?;
            let adapter = train.adapter();
            seed_adapter(&adapter, &dev)?;
            let trainer = Trainer::new(&model, adapter, train_config(10))?;
            let (loss, g) = trainer.accumulate(&examples())?;
            let flat: Vec<Vec<f32>> = g
                .iter()
                .map(|t| t.flatten_all()?.to_vec1::<f32>())
                .collect::<Result<_>>()?;
            grads.push((loss, flat));
        }
        let (l32, g32) = &grads[0];
        let (l16, g16) = &grads[1];
        assert!((l32 - l16).abs() < 0.05 * l32.abs(), "loss {l32} vs {l16}");
        let mut worst = 1f64;
        let mut sum = 0f64;
        for (a, b) in g32.iter().zip(g16) {
            let dot: f64 = a
                .iter()
                .zip(b)
                .map(|(x, y)| (*x as f64) * (*y as f64))
                .sum();
            let na: f64 = a.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
            let nb: f64 = b.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
            let c = dot / (na * nb);
            worst = worst.min(c);
            sum += c;
        }
        let mean = sum / g32.len() as f64;
        eprintln!("BF16 cosine worst {worst:.4} mean {mean:.4} loss {l32} vs {l16}");
        assert!(worst > 0.9 && mean > 0.97, "worst {worst} mean {mean}");
        Ok(())
    }

    /// The merged BF16 shards hold, for every adapted weight, the engine's own dequantized base
    /// plus the adapter's delta (to BF16 rounding), no scale tensors of a dequantized weight, and
    /// every unadapted tensor of its own dtype unchanged. The adapter is the one read back from disk.
    #[test]
    fn merged_checkpoint_holds_base_plus_adapter() -> Result<()> {
        use crate::models::zen6::PREFIX;
        use crate::models::zen7_lora::{merged_delta, Adapter, Training};
        use crate::models::zen7_merge::{merge_out, Experts};
        let dev = Device::Cpu;
        let train = Training::new(
            lora_spec(0..=3),
            tiny_config().text().num_experts,
            dev.clone(),
        )
        .exact();
        let (_model, _, src) = train.load(|| tiny_model(&dev, DType::F32))?;
        let adapter = train.adapter();
        seed_adapter(&adapter, &dev)?;
        let saved = tempfile::tempdir().map_err(hanzo_ml::Error::msg)?;
        adapter.save(saved.path(), "tiny")?;
        let reloaded = Adapter::load(saved.path(), &dev)?;
        let bases = train.bases();
        let files = weights_in(src.path());

        let out = tempfile::tempdir().map_err(hanzo_ml::Error::msg)?;
        let report = merge_out(src.path(), &files, &reloaded, out.path(), Experts::Bf16)?;
        assert!(
            report.unmatched.is_empty(),
            "unmatched {:?}",
            report.unmatched
        );
        let mut merged = std::collections::HashMap::new();
        for f in weights_in(out.path()) {
            merged.extend(hanzo_ml::safetensors::load(&f, &dev)?);
        }
        let mut source = std::collections::HashMap::new();
        for f in &files {
            source.extend(hanzo_ml::safetensors::load(f, &dev)?);
        }
        assert!(!merged.keys().any(|n| n.ends_with(".weight_scale_inv")
            || n.ends_with(".weight_scale_2")
            || n.ends_with(".input_scale")));
        let expected: usize = reloaded
            .modules
            .values()
            .map(|f| f.experts().unwrap_or(1))
            .sum();
        assert_eq!(report.merged, expected);

        let scale = reloaded.spec.scale();
        let mut worst = 0f32;
        let mut adapted = std::collections::HashSet::new();
        for (key, f) in &reloaded.modules {
            let base = &bases[key];
            let delta = merged_delta(f, scale)?;
            let (layer, rest) = key
                .strip_prefix("layers.")
                .unwrap()
                .split_once('.')
                .unwrap();
            let pairs: Vec<(String, Tensor)> = match f.experts() {
                None => vec![(
                    format!("{PREFIX}layers.{layer}.{rest}.weight"),
                    (base + &delta)?,
                )],
                Some(e) => {
                    let proj = rest.rsplit('.').next().unwrap();
                    (0..e)
                        .map(|i| {
                            Ok((
                                format!("{PREFIX}layers.{layer}.mlp.experts.{i}.{proj}.weight"),
                                (base.get(i)? + delta.get(i)?)?,
                            ))
                        })
                        .collect::<Result<_>>()?
                }
            };
            for (name, want) in pairs {
                assert_eq!(merged[&name].dtype(), DType::BF16);
                let got = merged[&name].to_dtype(DType::F32)?;
                let rms = want.sqr()?.mean_all()?.sqrt()?.to_scalar::<f32>()?;
                // BF16 rounds to nearest: each element is within 2^-8 of itself; anything beyond is error.
                let excess = ((&got - &want)?.abs()? - want.abs()?.affine(1.0 / 256.0, 0.0)?)?;
                worst = worst.max(excess.max_all()?.to_scalar::<f32>()? / rms);
                adapted.insert(name);
            }
        }
        eprintln!("MERGE worst {worst:e} of rms");
        assert!(
            worst < 1e-2,
            "merged weight differs by {worst:e} of its rms"
        );

        let mut identical = 0;
        for (name, t) in &source {
            let Some(m) = merged.get(name) else { continue };
            if adapted.contains(name) || m.dtype() != t.dtype() || m.dims() != t.dims() {
                continue;
            }
            let (a, b) = (
                m.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?,
                t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?,
            );
            assert!(a == b, "{name} changed");
            identical += 1;
        }
        assert!(identical > 0);

        // Re-quantized experts: NVFP4 again, within quantization error of the BF16 merge.
        let q = tempfile::tempdir().map_err(hanzo_ml::Error::msg)?;
        let report = merge_out(src.path(), &files, &reloaded, q.path(), Experts::Nvfp4)?;
        assert_eq!(report.requantized, 4 * 8 * 3);
        let mut requant = std::collections::HashMap::new();
        for f in weights_in(q.path()) {
            requant.extend(hanzo_ml::safetensors::load(&f, &dev)?);
        }
        let mut worst_q = 0f32;
        for (name, bf16) in &merged {
            if !name.contains(".experts.") || !name.ends_with(".weight") {
                continue;
            }
            let p = name.strip_suffix(".weight").unwrap();
            assert_eq!(requant[name].dtype(), DType::U8, "{name}");
            assert!(requant.contains_key(&format!("{p}.input_scale")));
            let back = hanzo_quant::nvfp4::ops::nvfp4_dequantize(
                &requant[name],
                &requant[&format!("{p}.weight_scale")],
                Some(&requant[&format!("{p}.weight_scale_2")]),
                DType::F32,
            )?;
            let want = bf16.to_dtype(DType::F32)?;
            let rms = want.sqr()?.mean_all()?.sqrt()?.to_scalar::<f32>()?;
            let err = (back - &want)?
                .sqr()?
                .mean_all()?
                .sqrt()?
                .to_scalar::<f32>()?;
            worst_q = worst_q.max(err / rms);
            if name.contains(".gate_proj.") {
                let up = name.replace(".gate_proj.", ".up_proj.");
                let (g, u) = (
                    requant[&format!("{p}.weight_scale_2")].to_scalar::<f32>()?,
                    requant[&format!("{}.weight_scale_2", up.strip_suffix(".weight").unwrap())]
                        .to_scalar::<f32>()?,
                );
                assert_eq!(g, u, "{name} and its up projection share a global scale");
            }
        }
        eprintln!("REQUANT worst rms error {worst_q:e}");
        assert!(worst_q < 0.15, "requantized experts off by {worst_q}");
        Ok(())
    }

    fn weights_in(dir: &std::path::Path) -> Vec<std::path::PathBuf> {
        let mut v: Vec<_> = std::fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| p.extension().is_some_and(|e| e == "safetensors"))
            .collect();
        v.sort();
        v
    }

    /// A delta-net block inside the model has the gradient it has alone: the state pool takes the
    /// final state in place, and must not rewrite the initial state the backward pass reads.
    #[test]
    fn pooled_delta_net_gradient_equals_the_block_alone() -> Result<()> {
        let dev = Device::Cpu;
        let (model, _dir) = frozen_model(&dev)?;
        let ids = Tensor::new(&[1u32, 5, 9, 3, 7, 2, 11], &dev)?.unsqueeze(0)?;
        let (taps, _) = model.forward_taps(&ids)?;
        let head = taps.head.as_ref().expect("a head tap");
        let r = seeded(head.dims(), 1.0, 7, &dev)?;
        let grads = probe_loss(head, &r)?.backward()?;
        let LayerImpl::LinearAttention(gdn) = &model.layers[0].mix else {
            hanzo_ml::bail!("layer 0 is not a delta-net");
        };
        let (input, _, in_probe, out_probe) = &taps.blocks[0];
        let cotangent = grads.get(out_probe.as_tensor()).expect("output gradient");
        let u = hanzo_ml::Var::from_tensor(&input.detach())?;
        let out = gdn.forward(u.as_tensor(), &mut gdn.fresh_cache(&dev)?)?;
        let alone = probe_loss(&out, &cotangent.to_dtype(DType::F64)?)?.backward()?;
        let alone = alone.get(u.as_tensor()).expect("block gradient");
        let inside = grads.get(in_probe.as_tensor()).expect("input gradient");
        let rms = inside.sqr()?.mean_all()?.sqrt()?.to_scalar::<f32>()?;
        let worst = (alone - inside)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(
            worst / rms < 1e-4,
            "gradient differs by {:e} of its rms",
            worst / rms
        );
        Ok(())
    }

    /// Every layer's output and gradient, the head, the logits and each adapter gradient against the
    /// reference decoder in float64 (scripts/zen7_oracle), over the same checkpoint.
    #[test]
    #[ignore = "runs the pinned reference through uv"]
    fn parity_with_the_reference_decoder() -> Result<()> {
        use crate::models::zen7_lora::{LoraSpec, Training};
        use std::collections::HashMap;
        let dev = Device::Cpu;
        let spec = LoraSpec {
            rank: 2,
            alpha: 4.0,
            layers: 0..=3,
            attention: true,
            shared: true,
            routed: true,
        };
        let scale = spec.scale();
        let train = Training::new(spec, tiny_config().text().num_experts, dev.clone()).exact();
        let (model, _, ckpt) = train.load(|| tiny_model(&dev, DType::F32))?;
        let adapter = train.adapter();
        seed_adapter(&adapter, &dev)?;
        let ids = Tensor::new(&[1i64, 5, 9, 3, 7, 2, 11], &dev)?.unsqueeze(0)?;
        let (taps, logits) = model.forward_taps(&ids.to_dtype(DType::U32)?)?;
        let head = taps.head.as_ref().expect("a head tap");
        let r = seeded(head.dims(), 1.0, 7, &dev)?;
        let loss = probe_loss(head, &r)?;
        let grads = loss.backward()?;
        let grad = |t: &Tensor| -> Result<Tensor> {
            grads.get(t).cloned().ok_or_else(|| {
                hanzo_ml::Error::msg(format!(
                    "{:?} {:?} (tracked {}) has no gradient",
                    t.dims(),
                    t.dtype(),
                    t.track_op()
                ))
            })
        };
        let mut dump: HashMap<String, Tensor> = HashMap::new();
        // The first delta-net block alone: input, probe, output and the gradient to the input.
        if let LayerImpl::LinearAttention(gdn) = &model.layers[0].mix {
            let u = hanzo_ml::Var::from_tensor(&taps.blocks[0].0.detach())?;
            let mut cache = gdn.fresh_cache(&dev)?;
            let out = gdn.forward(u.as_tensor(), &mut cache)?;
            let probe = seeded(out.dims(), 1.0, 11, &dev)?;
            let g = probe_loss(&out, &probe)?.backward()?;
            dump.insert("gdn.in".into(), u.as_tensor().clone());
            dump.insert("gdn.r".into(), probe.to_dtype(DType::F32)?);
            dump.insert("gdn.out".into(), out.clone());
            dump.insert(
                "gdn.grad".into(),
                g.get(u.as_tensor()).expect("gdn grad").clone(),
            );
        }
        dump.insert("ids".into(), ids);
        dump.insert("h".into(), head.clone());
        dump.insert("logits".into(), logits);
        dump.insert("r".into(), r.to_dtype(DType::F32)?);
        for (i, (out, probe)) in taps.layers.iter().enumerate() {
            dump.insert(format!("layer.{i}.out"), out.clone());
            dump.insert(format!("layer.{i}.grad"), grad(probe.as_tensor())?);
        }
        for (i, t) in taps.mids.iter().enumerate() {
            dump.insert(format!("layer.{i}.mid"), t.clone());
        }
        for (i, (u, r, probe, out_probe)) in taps.blocks.iter().enumerate() {
            dump.insert(format!("layer.{i}.block_in"), u.clone());
            dump.insert(format!("layer.{i}.block_out"), r.clone());
            dump.insert(format!("layer.{i}.block_grad"), grad(probe.as_tensor())?);
            dump.insert(
                format!("layer.{i}.block_out_grad"),
                grad(out_probe.as_tensor())?,
            );
        }
        for (key, f) in &adapter.modules {
            dump.insert(format!("adapter.{key}.a"), f.a.as_tensor().clone());
            dump.insert(format!("adapter.{key}.b"), f.b.as_tensor().clone());
            dump.insert(format!("adapter.{key}.ga"), grad(f.a.as_tensor())?);
            dump.insert(format!("adapter.{key}.gb"), grad(f.b.as_tensor())?);
        }
        for (key, w) in train.bases() {
            dump.insert(format!("base.{key}"), w);
        }
        let out = tempfile::tempdir().map_err(hanzo_ml::Error::msg)?;
        hanzo_ml::safetensors::save(&dump, out.path().join("engine.safetensors"))?;
        let meta = serde_json::json!({
            "config": serde_json::to_value(&tiny_config().text_config).map_err(hanzo_ml::Error::wrap)?,
            "scale": scale,
            "modules": adapter.modules.keys().collect::<Vec<_>>(),
        });
        std::fs::write(out.path().join("spec.json"), meta.to_string())
            .map_err(hanzo_ml::Error::msg)?;
        let oracle = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("workspace root")
            .join("scripts/zen7_oracle");
        let run = std::process::Command::new("uv")
            .arg("run")
            .arg("--project")
            .arg(&oracle)
            .arg("python")
            .arg(oracle.join("parity.py"))
            .arg(ckpt.path())
            .arg(out.path())
            .output()
            .map_err(hanzo_ml::Error::msg)?;
        eprintln!("{}", String::from_utf8_lossy(&run.stdout));
        eprintln!("{}", String::from_utf8_lossy(&run.stderr));
        assert!(
            run.status.success(),
            "the reference disagrees with the engine"
        );
        Ok(())
    }

    use crate::models::zen7_loop::tests as loop_fixture;

    /// The tiny checkpoint with a loop over layers 2..4 (a delta-net, then attention) and mixers at
    /// layer 3, holding cache for `limits.max` of its 3 passes.
    fn looped_model(
        dtype: DType,
        limits: Limits,
        zero: bool,
    ) -> Result<(ModelWeights, tempfile::TempDir)> {
        let dev = Device::Cpu;
        let dir = tempfile::tempdir().map_err(hanzo_ml::Error::msg)?;
        let files = tiny_checkpoint(dir.path())?;
        let mut cfg = tiny_config();
        let mut lc = loop_fixture::cfg(3, (2, 4), &[3]);
        lc.pass_bias_shape = vec![2, 2, 8];
        let shape = LoopShape {
            streams: 4,
            hidden: 256,
            layers: 4,
            experts: 8,
        };
        std::fs::write(
            dir.path().join(&lc.weights_file),
            loop_fixture::file(&lc, &shape, zero),
        )
        .map_err(hanzo_ml::Error::msg)?;
        cfg.zen7_loop = Some(lc);
        let (vb, _) = Recorder::over(&files, dtype, &dev)?;
        let model = ModelWeights::with_limits(
            &cfg,
            vb,
            &files,
            Box::new(DummyDeviceMapper {
                nm_device: dev.clone(),
            }),
            AttentionImplementation::Eager,
            dtype,
            limits,
        )?;
        {
            let mut cache = model.cache.hybrid();
            let slot = cache.allocate_seq().expect("a free recurrent slot") as u32;
            cache.set_state_indices(Some(Tensor::new(&[slot], &dev)?));
            cache.set_state_indices_host(Some(vec![slot]));
        }
        Ok((model, dir))
    }

    fn passes_logits(
        model: &ModelWeights,
        toks: &[u32],
        chunks: &[usize],
        passes: &[usize],
    ) -> Result<Vec<f32>> {
        let (mut at, mut logits) = (0, None);
        for &len in chunks {
            let ids = Tensor::new(&toks[at..at + len], &Device::Cpu)?.unsqueeze(0)?;
            let prior = vec![toks[at.saturating_sub(2)..at].to_vec()];
            logits = Some(model.forward_with_batch_memory(
                &ids,
                &prior,
                &[at],
                vec![(len - 1, 1)],
                None,
                &[crate::memory::RequestMemoryScope::all()],
                &[],
                passes,
            )?);
            at += len;
        }
        logits
            .expect("a chunk")
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()
    }

    const LOOP_TOKS: [u32; 7] = [1, 5, 9, 3, 7, 2, 11];

    fn worst(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b)
            .map(|(a, b)| (a - b).abs() / (1.0 + b.abs()))
            .fold(0f32, f32::max)
    }

    /// One pass never touches the loop: bit-identical to a model without it, whether the pass
    /// count is named or left to the default.
    #[test]
    fn loop_one_pass_is_bit_exact_with_no_loop() -> Result<()> {
        let stock = tiny_last_logits(&LOOP_TOKS, &[7], DType::F32)?;
        let (m, _d) = looped_model(DType::F32, Limits { default: 1, max: 3 }, false)?;
        assert_eq!(passes_logits(&m, &LOOP_TOKS, &[7], &[1])?, stock);
        let (m, _d) = looped_model(DType::F32, Limits { default: 1, max: 3 }, false)?;
        assert_eq!(passes_logits(&m, &LOOP_TOKS, &[7], &[])?, stock);
        let (m, _d) = looped_model(DType::F32, Limits { default: 1, max: 3 }, false)?;
        assert_eq!(
            passes_logits(&m, &LOOP_TOKS, &[3, 4], &[1])?.len(),
            stock.len()
        );
        Ok(())
    }

    /// Zero loop weights re-enter the span from the anchor with the stock weights, so any pass count
    /// is the stock network: each pass has its own caches, and nothing is inserted twice into one.
    #[test]
    fn loop_zero_weights_are_the_stock_network() -> Result<()> {
        let stock = tiny_last_logits(&LOOP_TOKS, &[7], DType::F32)?;
        for t in [2usize, 3] {
            let (m, _d) = looped_model(DType::F32, Limits { default: 1, max: 3 }, true)?;
            assert_eq!(passes_logits(&m, &LOOP_TOKS, &[7], &[t])?, stock, "T={t}");
            let (m, _d) = looped_model(DType::F32, Limits { default: 1, max: 3 }, true)?;
            let got = passes_logits(&m, &LOOP_TOKS, &[3, 4], &[t])?;
            assert!(worst(&got, &stock) <= 1e-5, "T={t} chunked");
            let (m, _d) = looped_model(DType::F32, Limits { default: 1, max: 3 }, true)?;
            let got = passes_logits(&m, &LOOP_TOKS, &[1; 7], &[t])?;
            assert!(worst(&got, &stock) <= 2e-3, "T={t} stepped");
        }
        Ok(())
    }

    /// With live weights chunks and single steps carry every pass's KV and recurrent state as one
    /// pass over the whole prompt does, and each pass count is its own function.
    #[test]
    fn loop_chunked_matches_one_pass() -> Result<()> {
        let mut by_t = Vec::new();
        for t in [1usize, 2, 3] {
            let (m, _d) = looped_model(DType::F32, Limits { default: 1, max: 3 }, false)?;
            let whole = passes_logits(&m, &LOOP_TOKS, &[7], &[t])?;
            assert!(whole.iter().all(|v| v.is_finite()), "T={t}");
            for (chunks, bound) in [
                (&[3usize, 4][..], 1e-5f32),
                (&[2, 2, 3][..], 1e-5),
                (&[1; 7][..], if t > 1 { 1e-2 } else { 2e-3 }),
            ] {
                let (m, _d) = looped_model(DType::F32, Limits { default: 1, max: 3 }, false)?;
                let got = passes_logits(&m, &LOOP_TOKS, chunks, &[t])?;
                let w = worst(&got, &whole);
                assert!(w <= bound, "T={t} chunks {chunks:?}: {w:e}");
            }
            by_t.push(whole);
        }
        assert!(worst(&by_t[1], &by_t[0]) > 1e-4, "T=2 is T=1");
        assert!(worst(&by_t[2], &by_t[1]) > 1e-4, "T=3 is T=2");
        Ok(())
    }

    /// A request cannot name more passes than the server holds cache for.
    #[test]
    fn loop_refuses_what_the_cache_cannot_hold() -> Result<()> {
        let (m, _d) = looped_model(DType::F32, Limits { default: 1, max: 2 }, false)?;
        let err = passes_logits(&m, &LOOP_TOKS, &[7], &[3])
            .err()
            .unwrap()
            .to_string();
        assert!(err.contains("holds cache for 2"), "{err}");
        let (m, _, _d) = tiny_model(&Device::Cpu, DType::F32)?;
        assert!(crate::pipeline::NormalModel::recurrence(&m).is_none());
        Ok(())
    }

    /// End-to-end state-integrity proof across mixed early-halt (`T=1`) and full-`T=3` forwards:
    /// 1. Raising `passes` from 1 -> 3 mid-sequence (`offset > 0`) MUST fail fast on the stale
    ///    higher-pass GDN pool instead of silently running out-of-sync state.
    /// 2. Mixed-pass continuous batching (`rows = [1, 3]`) leaves the `passes=1` slot's higher-pass
    ///    GDN pools strictly untouched (`offset == 0`, exact zeros) while advancing the `passes=3`
    ///    slot bit-identically to a standalone `T=3` run.
    /// 3. Adaptive narrowing (`3 -> 1`) via `reset_seq_higher_passes` plus pass-aware
    ///    `advance_hybrid_seqlen_offset(..., 1)` keeps `recurrent_offset` consistent and never
    ///    advances abandoned higher-pass pools.
    #[test]
    fn loop_mixed_early_halt_and_full_t3_preserves_gdn_and_kv_state_integrity() -> Result<()> {
        let dev = Device::Cpu;

        // 1. Mid-sequence escalation from T=1 (offset 4) -> T=3 MUST reject stale higher-pass GDN.
        {
            let (m, _d) = looped_model(DType::F32, Limits { default: 1, max: 3 }, false)?;
            let ids0 = Tensor::new(&LOOP_TOKS[..4], &dev)?.unsqueeze(0)?;
            m.forward_with_batch_memory(
                &ids0,
                &[vec![]],
                &[0],
                vec![(3, 1)],
                None,
                &[crate::memory::RequestMemoryScope::all()],
                &[],
                &[1],
            )?;
            let ids1 = Tensor::new(&LOOP_TOKS[4..5], &dev)?.unsqueeze(0)?;
            let err = m
                .forward_with_batch_memory(
                    &ids1,
                    &[LOOP_TOKS[2..4].to_vec()],
                    &[4],
                    vec![(0, 1)],
                    None,
                    &[crate::memory::RequestMemoryScope::all()],
                    &[],
                    &[3],
                )
                .err()
                .expect("escalating 1->3 mid-sequence with empty pass 1/2 GDN must fail")
                .to_string();
            assert!(
                err.contains("recurrent state desync"),
                "expected recurrent state desync diagnostic, got: {err}"
            );
        }

        // 2. Mixed-pass batching (`rows = [1, 3]`) keeps slot 0's pass-1/2 GDN pools untouched
        //    at offset 0 (all zeros) while matching homogeneous `[1, 1]` (for row 0) and `[3, 3]`
        //    (for row 1) bit-for-bit, and matching standalone `batch=1` within quantized GEMM tol.
        {
            let run_batched = |row_passes: &[usize]| -> Result<(ModelWeights, tempfile::TempDir, Vec<f32>, Vec<f32>)> {
                let (m, d) = looped_model(DType::F32, Limits { default: 1, max: 3 }, false)?;
                let slot1 = {
                    let mut cache = m.cache.hybrid();
                    cache.allocate_seq().expect("second recurrent slot") as u32
                };
                assert_eq!(slot1, 1);
                {
                    let mut cache = m.cache.hybrid();
                    cache.set_state_indices(Some(Tensor::new(&[0u32, slot1], &dev)?));
                    cache.set_state_indices_host(Some(vec![0u32, slot1]));
                }
                let prefill_row = Tensor::new(&LOOP_TOKS[..4], &dev)?.unsqueeze(0)?;
                let prefill_ids = Tensor::cat(&[&prefill_row, &prefill_row], 0)?;
                let scopes = [
                    crate::memory::RequestMemoryScope::all(),
                    crate::memory::RequestMemoryScope::all(),
                ];
                let _ = m.forward_with_batch_memory(
                    &prefill_ids,
                    &[vec![], vec![]],
                    &[0, 0],
                    vec![(3, 1), (3, 1)],
                    None,
                    &scopes,
                    &[],
                    row_passes,
                )?;
                let mut last_logits = None;
                for pos in 4..7 {
                    let tok = Tensor::new(&[LOOP_TOKS[pos]], &dev)?.unsqueeze(0)?;
                    let ids = Tensor::cat(&[&tok, &tok], 0)?;
                    let prior = LOOP_TOKS[pos - 2..pos].to_vec();
                    last_logits = Some(m.forward_with_batch_memory(
                        &ids,
                        &[prior.clone(), prior],
                        &[pos, pos],
                        vec![(0, 1), (0, 1)],
                        None,
                        &scopes,
                        &[],
                        row_passes,
                    )?);
                }
                let logits = last_logits.unwrap().to_dtype(DType::F32)?;
                let r0 = logits.get(0)?.flatten_all()?.to_vec1::<f32>()?;
                let r1 = logits.get(1)?.flatten_all()?.to_vec1::<f32>()?;
                Ok((m, d, r0, r1))
            };

            let (m_ref1, _d1) = looped_model(DType::F32, Limits { default: 1, max: 3 }, false)?;
            let ref1 = passes_logits(&m_ref1, &LOOP_TOKS, &[4, 1, 1, 1], &[1])?;
            let (m_ref3, _d3) = looped_model(DType::F32, Limits { default: 1, max: 3 }, false)?;
            let ref3 = passes_logits(&m_ref3, &LOOP_TOKS, &[4, 1, 1, 1], &[3])?;

            let (_m11, _d11, ref1_b2, _) = run_batched(&[1, 1])?;
            let (_m33, _d33, _, ref3_b2) = run_batched(&[3, 3])?;
            let (m, _d, got1, got3) = run_batched(&[1, 3])?;

            assert!(
                worst(&got1, &ref1_b2) <= 1e-5,
                "mixed-pass row 0 (T=1) diverged from homogeneous [1,1] row 0: {}",
                worst(&got1, &ref1_b2)
            );
            assert!(
                worst(&got3, &ref3_b2) <= 1e-5,
                "mixed-pass row 1 (T=3) diverged from homogeneous [3,3] row 1: {}",
                worst(&got3, &ref3_b2)
            );
            assert!(
                worst(&got1, &ref1) <= 3e-3,
                "mixed-pass row 0 (T=1) diverged from standalone T=1: {}",
                worst(&got1, &ref1)
            );
            assert!(
                worst(&got3, &ref3) <= 1e-2,
                "mixed-pass row 1 (T=3) diverged from standalone T=3: {}",
                worst(&got3, &ref3)
            );

            // Inspect per-pass GDN pool offsets and storage: slot 0 MUST remain 0 on passes >= 1!
            let abandon_from = m
                .recurrence_abandon_layer(1)
                .expect("looped model has abandon layer for keep_passes=1");
            let cache = m.cache.hybrid();
            assert_eq!(cache.recurrent_offset(0), Some(7));
            assert_eq!(cache.recurrent_offset(1), Some(7));
            for (layer_idx, layer) in cache.caches.iter().enumerate() {
                if let crate::kv_cache::HybridLayerCache::Recurrent(pool) = layer {
                    if layer_idx >= abandon_from && layer_idx < cache.num_layers() {
                        assert_eq!(
                            pool.get_seqlen_offset(0),
                            0,
                            "slot 0 (passes=1) higher-pass pool at layer {layer_idx} was polluted"
                        );
                        if pool.is_materialized() {
                            let rec0 = pool
                                .recurrent_state
                                .get(0)?
                                .flatten_all()?
                                .to_vec1::<f32>()?;
                            assert!(
                                rec0.iter().all(|&v| v == 0.0),
                                "slot 0 (passes=1) higher-pass recurrent state at layer {layer_idx} is non-zero"
                            );
                        }
                        assert_eq!(
                            pool.get_seqlen_offset(1),
                            7,
                            "slot 1 (passes=3) higher-pass pool at layer {layer_idx} should be at 7"
                        );
                    }
                }
            }
        }

        // 3. Adaptive narrowing (`3 -> 1`) resets abandoned higher-pass banks AND pass-aware
        //    `advance_hybrid_seqlen_offset(&[4], 1)` never advances unrun pass-1/2 pools.
        {
            let (m, _d) = looped_model(DType::F32, Limits { default: 1, max: 3 }, false)?;
            let ids0 = Tensor::new(&LOOP_TOKS[..4], &dev)?.unsqueeze(0)?;
            m.forward_with_batch_memory(
                &ids0,
                &[vec![]],
                &[0],
                vec![(3, 1)],
                None,
                &[crate::memory::RequestMemoryScope::all()],
                &[],
                &[3],
            )?;

            // Even BEFORE reset, pass-aware advance for `passes=1` must NOT bump pass-1/2 pools!
            let abandon_from = m.recurrence_abandon_layer(1).unwrap();
            m.advance_hybrid_seqlen_offset(&[4], 1);
            {
                let cache = m.cache.hybrid();
                for (layer_idx, layer) in cache.caches.iter().enumerate() {
                    if let crate::kv_cache::HybridLayerCache::Recurrent(pool) = layer {
                        if layer_idx >= abandon_from && layer_idx < cache.num_layers() {
                            assert_eq!(
                                pool.get_seqlen_offset(0),
                                4,
                                "pass-1/2 pool {layer_idx} must not advance during passes=1 replay"
                            );
                        } else {
                            assert_eq!(pool.get_seqlen_offset(0), 5);
                        }
                    }
                }
            }

            // Resetting abandoned higher passes restores full offset coherence (`Some(5)`).
            {
                let mut cache = m.cache.hybrid();
                cache.reset_seq_higher_passes(0, abandon_from)?;
                assert_eq!(cache.recurrent_offset(0), Some(5));
                for (layer_idx, layer) in cache.caches.iter().enumerate() {
                    if let crate::kv_cache::HybridLayerCache::Recurrent(pool) = layer {
                        if layer_idx >= abandon_from && layer_idx < cache.num_layers() {
                            assert_eq!(pool.get_seqlen_offset(0), 0);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Safetensors checkpoint carrying `zen7_loop` + `zen7_loop_weights.safetensors` auto-loads
    /// with default=1 and max=MAX_LOOP_PASSES (9) without requiring env vars, keeps T=1 bit-exact
    /// with stock, executes T=2/3/5/9 with finite outputs, and rejects T=10.
    #[test]
    fn loop_autoloads_up_to_9x_without_env_vars() -> Result<()> {
        assert_eq!(resolve_pass_limits(false)?, Limits { default: 1, max: 1 });
        assert_eq!(
            resolve_pass_limits(true)?,
            Limits {
                default: 1,
                max: crate::models::zen7_loop::MAX_LOOP_PASSES,
            }
        );

        let stock = tiny_last_logits(&LOOP_TOKS, &[7], DType::F32)?;
        let dev = Device::Cpu;
        let dir = tempfile::tempdir().map_err(hanzo_ml::Error::msg)?;
        let files = tiny_checkpoint(dir.path())?;
        let mut cfg = tiny_config();
        let mut lc = loop_fixture::cfg(3, (2, 4), &[3]);
        lc.pass_bias_shape = vec![2, 2, 8];
        let shape = LoopShape {
            streams: 4,
            hidden: 256,
            layers: 4,
            experts: 8,
        };
        std::fs::write(
            dir.path().join(&lc.weights_file),
            loop_fixture::file(&lc, &shape, false),
        )
        .map_err(hanzo_ml::Error::msg)?;
        cfg.zen7_loop = Some(lc);

        let load_auto = || -> Result<ModelWeights> {
            let (vb, _) = Recorder::over(&files, DType::F32, &dev)?;
            let model = ModelWeights::new(
                &cfg,
                vb,
                &files,
                Box::new(DummyDeviceMapper {
                    nm_device: dev.clone(),
                }),
                AttentionImplementation::Eager,
                DType::F32,
            )?;
            {
                let mut cache = model.cache.hybrid();
                let slot = cache.allocate_seq().expect("a free recurrent slot") as u32;
                cache.set_state_indices(Some(Tensor::new(&[slot], &dev)?));
                cache.set_state_indices_host(Some(vec![slot]));
            }
            Ok(model)
        };

        let m = load_auto()?;
        assert_eq!(
            crate::pipeline::NormalModel::recurrence(&m),
            Some(Limits {
                default: 1,
                max: crate::models::zen7_loop::MAX_LOOP_PASSES,
            })
        );
        // Zero memory bloat at startup and after passes=1: higher-pass GDN pools remain
        // unmaterialized (0 bytes) and snapshots hold identical bytes to a 1-pass stock model.
        let stock_model = {
            let mut stock_cfg = tiny_config();
            stock_cfg.zen7_loop = None;
            let (vb, _) = Recorder::over(&files, DType::F32, &dev)?;
            let model = ModelWeights::new(
                &stock_cfg,
                vb,
                &files,
                Box::new(DummyDeviceMapper {
                    nm_device: dev.clone(),
                }),
                AttentionImplementation::Eager,
                DType::F32,
            )?;
            let slot = model.cache.hybrid().allocate_seq().expect("slot") as u32;
            model
                .cache
                .hybrid()
                .set_state_indices(Some(Tensor::new(&[slot], &dev)?));
            model
                .cache
                .hybrid()
                .set_state_indices_host(Some(vec![slot]));
            model
        };
        let stock_bytes = stock_model.cache.hybrid().allocated_recurrent_bytes();
        assert_eq!(
            m.cache.hybrid().allocated_recurrent_bytes(),
            stock_bytes,
            "9x-capable model must allocate identical startup recurrent bytes as stock 1x"
        );
        let _ = passes_logits(&m, &LOOP_TOKS, &[7], &[1])?;
        assert_eq!(
            m.cache.hybrid().allocated_recurrent_bytes(),
            stock_bytes,
            "passes=1 forward must not materialize higher-pass recurrent pools"
        );
        let snaps_1x: usize = m
            .cache
            .hybrid()
            .snapshot_recurrent_state(0)?
            .iter()
            .map(|s| s.bytes())
            .sum();
        let _ = passes_logits(&stock_model, &LOOP_TOKS, &[7], &[])?;
        let stock_snaps: usize = stock_model
            .cache
            .hybrid()
            .snapshot_recurrent_state(0)?
            .iter()
            .map(|s| s.bytes())
            .sum();
        assert_eq!(
            snaps_1x, stock_snaps,
            "passes=1 prefix snapshot must not copy untouched higher-pass recurrent pools"
        );

        let m3 = load_auto()?;
        let _ = passes_logits(&m3, &LOOP_TOKS, &[7], &[3])?;
        let bytes_3x = m3.cache.hybrid().allocated_recurrent_bytes();
        let m9 = load_auto()?;
        let _ = passes_logits(&m9, &LOOP_TOKS, &[7], &[9])?;
        let bytes_9x = m9.cache.hybrid().allocated_recurrent_bytes();
        assert!(
            bytes_3x > stock_bytes && bytes_3x < bytes_9x,
            "passes=3 should materialize only passes 1..2 ({stock_bytes} < {bytes_3x} < {bytes_9x})"
        );
        drop(m);
        let m = load_auto()?;
        assert_eq!(
            crate::pipeline::NormalModel::recurrence_trained_passes(&m),
            Some(3)
        );
        // Default / T=1 is bit-exact with stock.
        assert_eq!(passes_logits(&m, &LOOP_TOKS, &[7], &[1])?, stock);

        // T=2, 3, 5, 9 all produce finite logits and diverge from T=1.
        for t in [2usize, 3, 5, 9] {
            let mt = load_auto()?;
            let got = passes_logits(&mt, &LOOP_TOKS, &[7], &[t])?;
            assert!(got.iter().all(|v| v.is_finite()), "auto T={t} non-finite");
            assert!(worst(&got, &stock) > 1e-4, "auto T={t} == T=1");
        }
        // T=10 is refused.
        let m10 = load_auto()?;
        let err = passes_logits(&m10, &LOOP_TOKS, &[7], &[10])
            .err()
            .unwrap()
            .to_string();
        assert!(err.contains("holds cache for 9"), "{err}");
        Ok(())
    }

    /// GGUF door: sibling `config.json["zen7_loop"]` + `zen7_loop_weights.safetensors` auto-attach,
    /// expanded paged metadata, `passes` forwarding (`1` bit-exact, `2`/`3` chunked parity, `4`
    /// refused), and rejection of non-finite sidecars.
    #[test]
    fn gguf_loop_attach_from_dir_and_pass_forwarding() -> Result<()> {
        let bytes = gguf(73)?;
        let stock_m = model(&bytes)?;
        let stock = passes_logits(&stock_m, &LOOP_TOKS, &[7], &[])?;

        let dir = tempfile::tempdir().map_err(hanzo_ml::Error::msg)?;
        let mut lc = loop_fixture::cfg(3, (2, 4), &[3]);
        lc.pass_bias_shape = vec![2, 2, EXPERTS];
        let shape = LoopShape {
            streams: STREAMS,
            hidden: HIDDEN,
            layers: 4,
            experts: EXPERTS,
        };
        std::fs::write(
            dir.path().join("config.json"),
            serde_json::json!({ "zen7_loop": lc }).to_string(),
        )
        .map_err(hanzo_ml::Error::msg)?;
        let clean_weights = loop_fixture::file(&lc, &shape, false);
        std::fs::write(dir.path().join(&lc.weights_file), &clean_weights)
            .map_err(hanzo_ml::Error::msg)?;

        // max == 1 is a no-op with zero extra cache.
        let mut m1 = model(&bytes)?;
        assert!(!m1.attach_loop_from_dir_with_limits(dir.path(), Limits { default: 1, max: 1 })?);
        assert!(m1.recurrence_limits().is_none());
        assert!(m1.can_use_decode_graph(&[1]));

        // Attach 3 passes onto GGUF model (and verify 10 passes is rejected).
        let mut m10 = model(&bytes)?;
        assert!(m10
            .attach_loop_from_dir_with_limits(
                dir.path(),
                Limits {
                    default: 1,
                    max: 10
                }
            )
            .is_err());

        let mut m = model(&bytes)?;
        assert!(m.attach_loop_from_dir_with_limits(dir.path(), Limits { default: 1, max: 3 })?);
        assert_eq!(m.recurrence_limits(), Some(Limits { default: 1, max: 3 }));
        assert_eq!(m.recurrence_trained_passes(), Some(3));
        assert!(m.can_use_decode_graph(&[1]));
        assert_eq!(m.effective_decode_passes(&[]), 1);
        assert_eq!(m.effective_decode_passes(&[3]), 3);
        // 3 passes over 1 attention layer in core (layer 3) -> 3 main KV + 3 QSA index = 6 paged entries.
        let meta = m.paged_meta().expect("looped GGUF expands paged_meta");
        assert_eq!(
            crate::paged_attention::ModelConfigLike::kv_layers(meta).len(),
            6
        );
        assert_eq!(m.expand_layer_devices(&vec![None; 4]).len(), 8);

        let fresh_gguf_looped = || -> Result<ModelWeights> {
            let mut gm = model(&bytes)?;
            gm.attach_loop_from_dir_with_limits(dir.path(), Limits { default: 1, max: 3 })?;
            gm.reset_single_slot_cache()?;
            Ok(gm)
        };

        // T=1 (named or default) is bit-exact with stock GGUF.
        assert_eq!(
            passes_logits(&fresh_gguf_looped()?, &LOOP_TOKS, &[7], &[1])?,
            stock
        );
        assert_eq!(
            passes_logits(&fresh_gguf_looped()?, &LOOP_TOKS, &[7], &[])?,
            stock
        );

        // T=2 and T=3: distinct finite outputs and chunked == one-pass parity.
        let mut by_t = vec![stock];
        for t in [2usize, 3] {
            let whole = passes_logits(&fresh_gguf_looped()?, &LOOP_TOKS, &[7], &[t])?;
            assert!(whole.iter().all(|v| v.is_finite()), "GGUF T={t}");
            let chunked = passes_logits(&fresh_gguf_looped()?, &LOOP_TOKS, &[3, 4], &[t])?;
            assert!(worst(&chunked, &whole) <= 1e-5, "GGUF T={t} chunked");
            by_t.push(whole);
        }
        assert!(worst(&by_t[1], &by_t[0]) > 1e-4, "GGUF T=2 != T=1");
        assert!(worst(&by_t[2], &by_t[1]) > 1e-4, "GGUF T=3 != T=2");

        // Requesting more passes than cached fails cleanly.
        let err = passes_logits(&fresh_gguf_looped()?, &LOOP_TOKS, &[7], &[4])
            .err()
            .unwrap()
            .to_string();
        assert!(err.contains("holds cache for 3"), "{err}");

        // Corrupt (NaN) sidecar rejected cleanly on GGUF attach.
        let st = safetensors::SafeTensors::deserialize(&clean_weights).unwrap();
        let mut owned: Vec<(String, safetensors::Dtype, Vec<usize>, Vec<u8>)> = Vec::new();
        for (name, view) in st.tensors() {
            let mut data = view.data().to_vec();
            if name == "zen7_loop.pass_bias" {
                data[0..4].copy_from_slice(&f32::NAN.to_le_bytes());
            }
            owned.push((name, view.dtype(), view.shape().to_vec(), data));
        }
        let views: Vec<(String, safetensors::tensor::TensorView<'_>)> = owned
            .iter()
            .map(|(n, dt, sh, b)| {
                (
                    n.clone(),
                    safetensors::tensor::TensorView::new(*dt, sh.clone(), b).unwrap(),
                )
            })
            .collect();
        std::fs::write(
            dir.path().join(&lc.weights_file),
            safetensors::tensor::serialize(views, None).unwrap(),
        )
        .map_err(hanzo_ml::Error::msg)?;
        let mut bad_m = model(&bytes)?;
        let err = bad_m
            .attach_loop_from_dir_with_limits(dir.path(), Limits { default: 1, max: 3 })
            .err()
            .unwrap()
            .to_string();
        assert!(err.contains("non-finite"), "{err}");
        Ok(())
    }

    #[test]
    fn gguf_loop_attach_from_explicit_file_preserves_single_slot_cache() -> Result<()> {
        let bytes = gguf(79)?;
        let stock_m = model(&bytes)?;
        stock_m.reset_single_slot_cache()?;
        let stock = passes_logits(&stock_m, &LOOP_TOKS, &[7], &[])?;

        let dir = tempfile::tempdir().map_err(hanzo_ml::Error::msg)?;
        let mut lc = loop_fixture::cfg(3, (2, 4), &[3]);
        lc.pass_bias_shape = vec![2, 2, EXPERTS];
        let shape = LoopShape {
            streams: STREAMS,
            hidden: HIDDEN,
            layers: 4,
            experts: EXPERTS,
        };
        std::fs::write(
            dir.path().join("config.json"),
            serde_json::json!({ "zen7_loop": lc }).to_string(),
        )
        .map_err(hanzo_ml::Error::msg)?;
        let clean_weights = loop_fixture::file(&lc, &shape, false);
        let custom_path = dir.path().join("explicit_loop_weights.safetensors");
        std::fs::write(&custom_path, &clean_weights).map_err(hanzo_ml::Error::msg)?;

        // Simulate `load_zen7_gguf_for_compile`: initialize single-slot cache BEFORE attaching loop.
        let mut m = model(&bytes)?;
        m.reset_single_slot_cache()?;
        assert!(m.attach_loop_from_file(&custom_path, Limits { default: 1, max: 3 })?);
        assert_eq!(m.loop_span(), Some((2, 4)));
        assert_eq!(m.loop_limits(), Some(Limits { default: 1, max: 3 }));
        assert_eq!(m.loop_sha256().map(str::len), Some(64));

        // Forward immediately WITHOUT another reset_single_slot_cache(): single slot was preserved!
        let p1 = passes_logits(&m, &LOOP_TOKS, &[7], &[1])?;
        assert_eq!(p1, stock);

        m.reset_single_slot_cache()?;
        let p2 = passes_logits(&m, &LOOP_TOKS, &[7], &[2])?;
        m.reset_single_slot_cache()?;
        let p3 = passes_logits(&m, &LOOP_TOKS, &[7], &[3])?;
        assert!(
            worst(&p2, &p1) > 1e-4,
            "explicit file T=2 must diverge from T=1"
        );
        assert!(
            worst(&p3, &p2) > 1e-4,
            "explicit file T=3 must diverge from T=2"
        );
        Ok(())
    }

    /// The safetensors door runs QSA as the GGUF door does: its attention layer reads the indexer
    /// (2 groups of 4 tokens, a width of 11), the context is the config's, and past the width
    /// chunks that split groups and cross it carry the index as one pass does. Single steps are
    /// left to the GGUF door's `sparse_forwards_match_one_pass`, through the same `qsa::forward`:
    /// here a step carries this door's W4A4 rounding (2e-3 in `tiny_chunked_matches_one_pass`),
    /// which past the width can move a top-k selection.
    #[test]
    fn tiny_sparse_matches_one_pass() -> Result<()> {
        let (model, _, _dir) = tiny_model(&Device::Cpu, DType::F32)?;
        assert_eq!(model.qsa, Some(qsa::Config::new(2, 64, 4, 8)?));
        assert_eq!(model.qsa.map(|c| c.width()), Some(11));
        assert_eq!(model.max_seq_len, 4096);
        assert_eq!(model.indexer_budget, 8);
        let toks: Vec<u32> = (0..40u32).map(|i| (i * 7 + i / 5) % 512).collect();
        let whole = tiny_last_logits(&toks, &[toks.len()], DType::F32)?;
        assert!(whole.iter().all(|v| v.is_finite()));
        let runs: [&[usize]; 4] = [&[13, 27], &[2, 10, 28], &[11, 2, 9, 18], &[12, 12, 16]];
        for chunks in runs {
            let got = tiny_last_logits(&toks, chunks, DType::F32)?;
            let worst = got
                .iter()
                .zip(&whole)
                .map(|(a, b)| (a - b).abs() / (1.0 + b.abs()))
                .fold(0f32, f32::max);
            assert!(
                worst <= 1e-5,
                "chunks {chunks:?}: worst relative error {worst:e}"
            );
        }
        Ok(())
    }

    fn tiny_json() -> String {
        serde_json::to_string(&tiny_config()).expect("config serializes")
    }

    #[test]
    fn from_causal_lm_name_maps_zen6() {
        use crate::pipeline::NormalLoaderType;
        for legacy in crate::legacy::spellings::ARCHITECTURES {
            assert_eq!(
                NormalLoaderType::from_causal_lm_name(legacy).unwrap(),
                NormalLoaderType::Zen6
            );
        }
        let t = NormalLoaderType::from_causal_lm_name("Zen7ForCausalLM").unwrap();
        assert_eq!(t, NormalLoaderType::Zen6);
        assert_eq!(t.to_string(), "zen7");
        assert_eq!(
            "zen6".parse::<NormalLoaderType>().unwrap(),
            NormalLoaderType::Zen6
        );
        assert_eq!(
            "zen7".parse::<NormalLoaderType>().unwrap(),
            NormalLoaderType::Zen6
        );
        assert_eq!(
            serde_json::from_str::<NormalLoaderType>("\"zen7\"").unwrap(),
            NormalLoaderType::Zen6
        );
    }

    /// The registered loader builds the tiny checkpoint from its config.json and runs it through
    /// `NormalModel::forward` to the same logits as the model built directly.
    #[test]
    fn normal_loader_runs_tiny_checkpoint() -> Result<()> {
        use crate::pipeline::text_models_inputs_processor::FlashParams;
        use crate::pipeline::{ModelForwardContext, NormalModel};
        use crate::pipeline::{NormalLoadingMetadata, NormalModelLoader};
        let dev = Device::Cpu;
        let dir = tempfile::tempdir().map_err(hanzo_ml::Error::msg)?;
        let files = tiny_checkpoint(dir.path())?;
        let vb = unsafe {
            hanzo_quant::ShardedSafeTensors::sharded(
                &files,
                DType::F32,
                &dev,
                None,
                Arc::new(|_| true),
            )?
        };
        let meta = NormalLoadingMetadata {
            weights: files.clone(),
            mapper: Box::new(DummyDeviceMapper {
                nm_device: dev.clone(),
            }),
            loading_isq: false,
            real_device: dev.clone(),
            multi_progress: Arc::new(indicatif::MultiProgress::new()),
            matformer_slicing_config: None,
            switch_linear_adapter_layers: Vec::new(),
        };
        let model = crate::pipeline::Zen6Loader
            .load(&tiny_json(), vb, meta, AttentionImplementation::Eager)
            .map_err(hanzo_ml::Error::msg)?;
        assert_eq!(model.config().num_layers, 4);
        // Layer 3's K/V and, past the depth of 4, its QSA index entry.
        assert_eq!(model.model_config().kv_layers(), vec![3, 4 + 3]);
        {
            let mut cache = model.cache().hybrid();
            let slot = cache.allocate_seq().expect("a free recurrent slot") as u32;
            cache.set_state_indices(Some(Tensor::new(&[slot], &dev)?));
            cache.set_state_indices_host(Some(vec![slot]));
        }
        const T: [u32; 5] = [1, 5, 9, 3, 7];
        let ids = Tensor::new(&T, &dev)?.unsqueeze(0)?;
        let (offsets, lens, pos, prior) = ([0usize], [(T.len() - 1, 1)], [0usize], [vec![]]);
        let flash = FlashParams::empty(true);
        let mut ctx =
            ModelForwardContext::new(&offsets, &lens, &pos, None, &flash).with_prior(&prior);
        let got = NormalModel::forward(model.as_ref(), &ids, &mut ctx)?;
        let want = tiny_last_logits(&T, &[T.len()], DType::F32)?;
        let got = got.flatten_all()?.to_vec1::<f32>()?;
        assert_eq!(got, want);
        Ok(())
    }

    fn write_raw_safetensors(
        path: &std::path::Path,
        entries: &[(String, Vec<u8>, Vec<usize>, &str)],
    ) -> Result<()> {
        let mut header = serde_json::Map::new();
        let mut at = 0usize;
        let mut data: Vec<u8> = Vec::new();
        for (name, bytes, shape, dtype) in entries {
            header.insert(
                name.clone(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [at, at + bytes.len()]
                }),
            );
            at += bytes.len();
            data.extend_from_slice(bytes);
        }
        let json = serde_json::to_vec(&header).map_err(hanzo_ml::Error::wrap)?;
        let mut file = (json.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(&json);
        file.extend_from_slice(&data);
        std::fs::write(path, &file).map_err(hanzo_ml::Error::wrap)
    }

    /// Build a miniature Zen 7 NVFP4 checkpoint with BF16 dense layers (`self_attn`,
    /// `linear_attn`, `shared_expert`), multi-file sharded FP8 PLE table (shards split across two
    /// files, `weight_scale` in either BF16 or F32 and optionally in a third file), and routed
    /// NVFP4 experts in either ModelOpt (`weight`/`weight_scale_2`/`input_scale`) or
    /// `compressed-tensors` (`weight_packed`/`weight_global_scale`/`input_global_scale`,
    /// reciprocal `[1]` scales) layout.
    fn tiny_zen7_nvfp4_checkpoint(
        arch: &str,
        dir: &std::path::Path,
        compressed_tensors: bool,
    ) -> Result<(Vec<std::path::PathBuf>, String)> {
        let base_dir = dir.join("base");
        std::fs::create_dir_all(&base_dir).map_err(hanzo_ml::Error::wrap)?;
        let base_files = tiny_checkpoint(&base_dir)?;
        let mut tensors = std::collections::HashMap::new();
        for f in &base_files {
            tensors.extend(hanzo_ml::safetensors::load(f, &Device::Cpu)?);
        }

        // Convert block-FP8 dense layers (self_attn, linear_attn, shared_expert) into BF16 dense
        // weights without `weight_scale_inv`, matching third-party NVFP4 builds of the base.
        let scale_inv_keys: Vec<String> = tensors
            .keys()
            .filter(|k| k.ends_with(".weight_scale_inv"))
            .cloned()
            .collect();
        for sk in scale_inv_keys {
            let prefix = sk.strip_suffix(".weight_scale_inv").unwrap();
            let wk = format!("{prefix}.weight");
            let w_fp8 = tensors.remove(&wk).expect("weight for weight_scale_inv");
            let sc = tensors.remove(&sk).expect("weight_scale_inv");
            let (rows, cols) = w_fp8.dims2()?;
            let (sr, sc_cols) = sc.dims2()?;
            let sc_exp = sc
                .to_dtype(DType::F32)?
                .reshape((sr, 1, sc_cols, 1))?
                .broadcast_as((sr, 128, sc_cols, 128))?
                .reshape((sr * 128, sc_cols * 128))?
                .narrow(0, 0, rows)?
                .narrow(1, 0, cols)?;
            let w_bf16 = (w_fp8.to_dtype(DType::F32)? * sc_exp)?.to_dtype(DType::BF16)?;
            tensors.insert(wk, w_bf16);
        }

        // Extract PLE shards and weight_scale to write them across multiple safetensors files.
        let mut ple_shards: Vec<(usize, String, Vec<u8>, Vec<usize>)> = Vec::new();
        let shard_keys: Vec<String> = tensors
            .keys()
            .filter(|k| k.contains(".ngram_embedding.shard_"))
            .cloned()
            .collect();
        for k in shard_keys {
            let t = tensors.remove(&k).unwrap();
            let idx: usize = k
                .split(".shard_")
                .nth(1)
                .unwrap()
                .strip_suffix(".weight")
                .unwrap()
                .parse()
                .unwrap();
            let bytes: Vec<u8> = t
                .flatten_all()?
                .to_vec1::<float8::F8E4M3>()?
                .into_iter()
                .map(|v| v.to_bits())
                .collect();
            ple_shards.push((idx, k, bytes, t.dims().to_vec()));
        }
        ple_shards.sort_by_key(|(i, _, _, _)| *i);

        let ple_scale_key = tensors
            .keys()
            .find(|k| k.ends_with("ngram_embedding.weight_scale"))
            .cloned()
            .expect("ple weight_scale");
        let ple_scale_val = tensors
            .remove(&ple_scale_key)
            .unwrap()
            .flatten_all()?
            .to_dtype(DType::F32)?
            .to_vec1::<f32>()?[0];

        // If compressed-tensors, rewrite routed expert keys and invert global scales to F32 [1].
        if compressed_tensors {
            let expert_w_keys: Vec<String> = tensors
                .keys()
                .filter(|k| k.contains(".mlp.experts.") && k.ends_with(".weight"))
                .cloned()
                .collect();
            for wk in expert_w_keys {
                let p = wk.strip_suffix(".weight").unwrap();
                let q = tensors.remove(&wk).unwrap();
                tensors.insert(format!("{p}.weight_packed"), q);

                let ws2 = tensors
                    .remove(&format!("{p}.weight_scale_2"))
                    .unwrap()
                    .to_scalar::<f32>()?;
                tensors.insert(
                    format!("{p}.weight_global_scale"),
                    Tensor::from_vec(vec![1.0f32 / ws2], (1,), &Device::Cpu)?,
                );

                let is = tensors
                    .remove(&format!("{p}.input_scale"))
                    .unwrap()
                    .to_scalar::<f32>()?;
                tensors.insert(
                    format!("{p}.input_global_scale"),
                    Tensor::from_vec(vec![1.0f32 / is], (1,), &Device::Cpu)?,
                );
            }
        }

        let main_file = dir.join("model-main.safetensors");
        hanzo_ml::safetensors::save(&tensors, &main_file)?;

        // Split 4 PLE shards across 2 files; put weight_scale in ple-000 as BF16 (primitive-ai)
        // or in a separate 3rd file as F32 (RadixArk).
        let mid = ple_shards.len() / 2;
        let mut ple0: Vec<(String, Vec<u8>, Vec<usize>, &str)> = Vec::new();
        let mut ple1: Vec<(String, Vec<u8>, Vec<usize>, &str)> = Vec::new();
        for (idx, k, bytes, shape) in ple_shards {
            if idx < mid {
                ple0.push((k, bytes, shape, "F8_E4M3"));
            } else {
                ple1.push((k, bytes, shape, "F8_E4M3"));
            }
        }
        let mut files = vec![main_file];
        if compressed_tensors {
            // primitive-ai layout: BF16 [1] weight_scale in ple-000, shards spread across ple-000 & ple-001.
            ple0.push((
                ple_scale_key,
                half::bf16::from_f32(ple_scale_val).to_le_bytes().to_vec(),
                vec![1],
                "BF16",
            ));
            let f0 = dir.join("ple-000.safetensors");
            let f1 = dir.join("ple-001.safetensors");
            write_raw_safetensors(&f0, &ple0)?;
            write_raw_safetensors(&f1, &ple1)?;
            files.extend([f0, f1]);
        } else {
            // RadixArk layout: shards spread across model-00001 & model-00002, F32 [1] weight_scale in model-00003.
            let f0 = dir.join("model-00001.safetensors");
            let f1 = dir.join("model-00002.safetensors");
            let f2 = dir.join("model-00003.safetensors");
            write_raw_safetensors(&f0, &ple0)?;
            write_raw_safetensors(&f1, &ple1)?;
            write_raw_safetensors(
                &f2,
                &[(
                    ple_scale_key,
                    ple_scale_val.to_le_bytes().to_vec(),
                    vec![1],
                    "F32",
                )],
            )?;
            files.extend([f0, f1, f2]);
        }

        let quant_json = if compressed_tensors {
            serde_json::json!({
                "quant_method": "compressed-tensors",
                "format": "nvfp4-pack-quantized",
                "quantization_status": "compressed",
                "kv_cache_scheme": null,
                "config_groups": {
                    "group_0": {
                        "targets": ["re:.*\\.mlp\\.experts\\.\\d+\\.(gate_proj|up_proj|down_proj)$"],
                        "weights": {
                            "num_bits": 4,
                            "type": "float",
                            "strategy": "tensor_group",
                            "group_size": 16,
                            "symmetric": true,
                            "dynamic": false,
                            "observer": "minmax"
                        },
                        "input_activations": {
                            "num_bits": 4,
                            "type": "float",
                            "strategy": "tensor_group",
                            "group_size": 16,
                            "symmetric": true,
                            "dynamic": "local",
                            "observer": null
                        },
                        "output_activations": null,
                        "format": "nvfp4-pack-quantized"
                    }
                },
                "ignore": [
                    "re:.*\\.ple\\..*",
                    "re:.*visual.*",
                    "re:.*embed_tokens.*",
                    "re:.*mtp.*",
                    "re:.*norm.*",
                    "re:.*\\.mlp\\.gate$",
                    "re:.*shared_expert.*",
                    "re:.*hyper_connection.*",
                    "re:.*indexer.*",
                    "re:.*conv1d.*",
                    "lm_head",
                    "re:.*lm_head$",
                    "re:.*\\.self_attn\\..*",
                    "re:.*\\.linear_attn\\..*"
                ]
            })
        } else {
            serde_json::json!({
                "quant_method": "modelopt",
                "quant_algo": "MIXED_PRECISION",
                "quantized_layers": {
                    "model.language_model.layers.0.mlp.experts": {"quant_algo": "NVFP4", "group_size": 16},
                    "model.language_model.layers.1.mlp.experts": {"quant_algo": "NVFP4", "group_size": 16},
                    "model.language_model.layers.2.mlp.experts": {"quant_algo": "NVFP4", "group_size": 16},
                    "model.language_model.layers.3.mlp.experts": {"quant_algo": "NVFP4", "group_size": 16},
                    "model.language_model.layers.1.ple.ple_embedding.ngram_embedding": {"quant_algo": "FP8"}
                },
                "ignore": [
                    "lm_head",
                    "model.language_model.embed_tokens",
                    "model.language_model.hyper_connection_mixer*",
                    "model.language_model.layers.*.self_attn*",
                    "model.language_model.layers.*.linear_attn*",
                    "model.language_model.layers.*.mlp.gate",
                    "model.language_model.layers.*.mlp.shared_expert*",
                    "model.language_model.layers.*.mlp.shared_expert_gate",
                    "model.language_model.layers.*.attn_hyper_connection*",
                    "model.language_model.layers.*.mlp_hyper_connection*",
                    "model.language_model.layers.1.ple.key_proj",
                    "model.language_model.layers.1.ple.value_proj",
                    "model.language_model.layers.1.ple.conv1d",
                    "model.visual*",
                    "mtp*"
                ]
            })
        };

        let mut cfg = tiny_config();
        cfg.architectures = vec![arch.into()];
        cfg.quantization_config = Some(quant_json);
        let cfg_str = serde_json::to_string(&cfg).expect("config serializes");
        Ok((files, cfg_str))
    }

    /// End-to-end Zen 7 (`Zen6Loader`) parity test across BOTH
    /// `modelopt` and `compressed-tensors` layouts:
    /// - BF16 dense layers (`self_attn`, `linear_attn`, `shared_expert`, `mlp.gate`, `lm_head`)
    /// - Multi-file sharded FP8 PLE table (BF16 scale in shard 0 vs F32 scale in separate shard)
    /// - Routed NVFP4 experts (`weight`/`weight_scale_2`/`input_scale` vs
    ///   `weight_packed`/`weight_global_scale`/`input_global_scale` reciprocal scales)
    /// Both checkpoints must load cleanly and produce matching logits!
    #[test]
    fn zen7_nvfp4_modelopt_and_compressed_tensors_parity() -> Result<()> {
        use crate::pipeline::text_models_inputs_processor::FlashParams;
        use crate::pipeline::QuantizationConfigShim;
        use crate::pipeline::{
            ModelForwardContext, NormalLoaderType, NormalLoadingMetadata, NormalModel,
            NormalModelLoader,
        };
        for arch in
            std::iter::once("Zen7ForCausalLM").chain(crate::legacy::spellings::ARCHITECTURES)
        {
            assert_eq!(
                NormalLoaderType::from_causal_lm_name(arch).unwrap(),
                NormalLoaderType::Zen6
            );
        }

        let dev = Device::Cpu;
        let run_variant = |arch: &str, compressed_tensors: bool| -> Result<Vec<f32>> {
            let dir = tempfile::tempdir().map_err(hanzo_ml::Error::msg)?;
            let (files, cfg_json) =
                tiny_zen7_nvfp4_checkpoint(arch, dir.path(), compressed_tensors)?;

            // Verify pack_factor and ISQ guard on both NVFP4 config formats.
            assert_eq!(
                QuantizationConfigShim::get_quant_config_pack_factor(&cfg_json, DType::BF16)
                    .map_err(hanzo_ml::Error::msg)?,
                4
            );
            assert!(
                QuantizationConfigShim::reject_isq_for_nvfp4(
                    &cfg_json,
                    Some(hanzo_quant::IsqType::Q4K)
                )
                .is_err(),
                "--isq must be refused over pre-quantized NVFP4 checkpoints"
            );
            QuantizationConfigShim::reject_isq_for_nvfp4(&cfg_json, None)
                .map_err(hanzo_ml::Error::msg)?;

            let vb = unsafe {
                hanzo_quant::ShardedSafeTensors::sharded(
                    &files,
                    DType::F32,
                    &dev,
                    None,
                    Arc::new(|_| true),
                )?
            };
            let meta = NormalLoadingMetadata {
                weights: files.clone(),
                mapper: Box::new(DummyDeviceMapper {
                    nm_device: dev.clone(),
                }),
                loading_isq: false,
                real_device: dev.clone(),
                multi_progress: Arc::new(indicatif::MultiProgress::new()),
                matformer_slicing_config: None,
                switch_linear_adapter_layers: Vec::new(),
            };
            let model = crate::pipeline::Zen6Loader
                .load(&cfg_json, vb, meta, AttentionImplementation::Eager)
                .map_err(hanzo_ml::Error::msg)?;
            {
                let mut cache = model.cache().hybrid();
                let slot = cache.allocate_seq().expect("a free recurrent slot") as u32;
                cache.set_state_indices(Some(Tensor::new(&[slot], &dev)?));
                cache.set_state_indices_host(Some(vec![slot]));
            }
            const T: [u32; 5] = [1, 5, 9, 3, 7];
            let ids = Tensor::new(&T, &dev)?.unsqueeze(0)?;
            let (offsets, lens, pos, prior) = ([0usize], [(T.len() - 1, 1)], [0usize], [vec![]]);
            let flash = FlashParams::empty(true);
            let mut ctx =
                ModelForwardContext::new(&offsets, &lens, &pos, None, &flash).with_prior(&prior);
            let out = NormalModel::forward(model.as_ref(), &ids, &mut ctx)?;
            out.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()
        };

        let modelopt_logits = run_variant("Zen7ForCausalLM", false)?;
        let ct_logits = run_variant("Zen7ForCausalLM", true)?;
        // A checkpoint published under the legacy class name loads through the same path and
        // yields the same logits.
        for legacy in crate::legacy::spellings::ARCHITECTURES {
            let legacy_logits = run_variant(legacy, false)?;
            assert_eq!(
                modelopt_logits, legacy_logits,
                "{legacy} must load identically"
            );
        }
        assert!(modelopt_logits.iter().all(|v| v.is_finite()));
        assert!(ct_logits.iter().all(|v| v.is_finite()));
        assert_eq!(modelopt_logits.len(), ct_logits.len());
        let max_diff = modelopt_logits
            .iter()
            .zip(&ct_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(
            max_diff <= 1e-4,
            "ModelOpt and compressed-tensors Zen 7 logits diverged by {max_diff:e}"
        );
        Ok(())
    }

    /// Only the attention layers hold paged K/V, each followed past the decoder depth by its QSA
    /// index entry (one head of the indexer's width, on the attention layer's device), and the
    /// device charge is the manifest's device entries: the n-gram table and hash are host-side and
    /// never charged.
    #[test]
    fn hybrid_kv_charges_attention_and_index_only() -> Result<()> {
        use crate::pipeline::DeviceMappedModelLoader;
        let json = tiny_json();
        let text = tiny_config().text().clone();
        let cfg = crate::pipeline::Zen6Loader
            .model_config(&json)
            .map_err(hanzo_ml::Error::msg)?;
        let attention: Vec<usize> = (0..4).filter(|&i| text.attention(i)).collect();
        assert_eq!(attention, vec![3]);
        assert_eq!(cfg.kv_layers(), vec![3, 4 + 3]);
        let spec = |l: usize| {
            (
                cfg.num_kv_heads_for_layer(l),
                cfg.k_head_dim_for_layer(l),
                cfg.v_head_dim_for_layer(l),
                cfg.kv_reader(l),
            )
        };
        let (kv, d, w) = (
            text.num_key_value_heads,
            text.head_dim,
            text.indexer_head_dim,
        );
        assert_eq!(spec(3), (kv, d, d, Some(3)));
        assert_eq!(spec(7), (1, w, w, Some(3)));
        assert_eq!(cfg.kv_cache_elements_per_token(), 2 * kv * d + 2 * w);
        Ok(())
    }

    /// The loader's charge for the real snapshot, from its config alone: the manifest's device
    /// bytes plus what is held wider on the device (f32 norms and GDN side tensors, the banks'
    /// alpha and global scale), the attention layers' KV and QSA index per token, and one
    /// sequence's state. The indexers add 12 x (640 x 2560 bf16 + 2 x 128 f32) = 39,333,888 bytes.
    #[test]
    #[ignore = "reads the Qwen3.8-Flash-Next snapshot's config"]
    fn zen6_accounting_matches_checkpoint() -> Result<()> {
        use crate::pipeline::DeviceMappedModelLoader;
        let json = std::fs::read_to_string(snapshot().join("config.json"))
            .map_err(hanzo_ml::Error::wrap)?;
        let (layers, rest) =
            crate::pipeline::Zen6Loader::sizes(&json).map_err(hanzo_ml::Error::msg)?;
        let estimate = layers.iter().sum::<usize>() + rest;
        println!(
            "estimate {estimate} B ({:.3} GiB)",
            estimate as f64 / (1u64 << 30) as f64
        );
        assert!(
            (74_934_629_888..=74_934_629_888 + (32 << 20)).contains(&estimate),
            "estimate {estimate}"
        );
        let per_token = crate::pipeline::Zen6Loader
            .model_config(&json)
            .map_err(hanzo_ml::Error::msg)?
            .kv_cache_elements_per_token();
        assert_eq!(per_token * DType::BF16.size_in_bytes(), 30_720);
        assert_eq!(per_token * DType::F8E4M3.size_in_bytes(), 15_360);
        assert_eq!(
            config(&snapshot()).text().state_bytes_per_sequence(),
            116_379_648
        );
        Ok(())
    }

    #[test]
    fn table_never_charged() -> Result<()> {
        use crate::models::zen6::Role;
        let json = tiny_json();
        let (layers, rest) =
            crate::pipeline::Zen6Loader::sizes(&json).map_err(hanzo_ml::Error::msg)?;
        let entries = manifest(tiny_config().text())?;
        let host: usize = entries
            .iter()
            .filter(|e| e.role == Role::Host)
            .map(|e| e.bytes())
            .sum();
        let table: usize = entries
            .iter()
            .filter(|e| e.name.contains("ngram_embedding"))
            .map(|e| e.bytes())
            .sum();
        assert!(table > 0 && host >= table);
        let pure: Vec<_> = entries
            .into_iter()
            .filter(|e| e.role == Role::Device)
            .collect();
        let charged: usize = layers.iter().sum::<usize>() + rest;
        let device: usize = pure
            .iter()
            .map(crate::pipeline::Zen6Loader::device_bytes)
            .sum();
        assert_eq!(charged, device, "every charged byte is a device entry's");
        Ok(())
    }

    /// The loader's per-layer estimate is what loading the tiny model on CUDA allocates: the
    /// default mempool's used bytes after the load, less before, within allocator rounding.
    /// Runs in a fresh subprocess because CUDA's default mempool is shared across all test threads
    /// in the parent binary, which otherwise perturbs `after - before` during parallel `cargo test`.
    #[test]
    #[cfg(feature = "cuda")]
    fn loader_estimate_equals_allocation() -> Result<()> {
        const ISOLATED_ENV: &str = "ENGINE_ZEN6_MEMPOOL_ISOLATED";
        const LEGACY_ISOLATED_ENV: &str = "HANZO_ZEN6_MEMPOOL_ISOLATED";
        if crate::engine_env_os(ISOLATED_ENV, LEGACY_ISOLATED_ENV).is_none() {
            let exe = std::env::current_exe().map_err(hanzo_ml::Error::msg)?;
            let mod_suffix = module_path!()
                .split_once("::")
                .map_or(module_path!(), |(_, rest)| rest);
            let test_name = format!("{mod_suffix}::loader_estimate_equals_allocation");
            let out = std::process::Command::new(exe)
                .env(ISOLATED_ENV, "1")
                .args(["--exact", &test_name, "--nocapture"])
                .output()
                .map_err(hanzo_ml::Error::msg)?;
            let stdout = String::from_utf8_lossy(&out.stdout);
            let stderr = String::from_utf8_lossy(&out.stderr);
            assert!(
                out.status.success() && stdout.contains("1 passed"),
                "isolated {test_name} failed (status {:?}):\nstdout:\n{stdout}\nstderr:\n{stderr}",
                out.status.code()
            );
            return Ok(());
        }

        use hanzo_ml::backend::BackendDevice;
        use hanzo_ml::cuda_backend::cudarc::driver::sys;
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        let Device::Cuda(cu) = &dev else {
            unreachable!()
        };
        let used = || -> u64 {
            cu.synchronize().expect("sync");
            let mut pool: sys::CUmemoryPool = std::ptr::null_mut();
            let mut v = 0u64;
            unsafe {
                sys::cuDeviceGetDefaultMemPool(&mut pool, cu.cuda_stream().context().cu_device());
                sys::cuMemPoolGetAttribute(
                    pool,
                    sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_USED_MEM_CURRENT,
                    (&mut v as *mut u64).cast(),
                );
            }
            v
        };
        let json = tiny_json();
        let (layers, rest) =
            crate::pipeline::Zen6Loader::sizes(&json).map_err(hanzo_ml::Error::msg)?;
        let estimate = (layers.iter().sum::<usize>() + rest) as u64;
        let before = used();
        let (model, _, _dir) = tiny_model(&dev, DType::BF16)?;
        let cache = cache_bytes(&model)?;
        let after = used();
        let weights = after - before - cache;
        let tensors = manifest(tiny_config().text())?.len() as u64;
        println!(
            "estimate {estimate}, allocated {weights} (+{cache} cache) over {tensors} tensors"
        );
        // the pool rounds each allocation up; nothing beyond that may differ
        assert!(
            weights >= estimate,
            "allocated {weights} under the estimate {estimate}"
        );
        assert!(
            weights - estimate <= tensors * 512,
            "allocated {weights}, estimate {estimate}"
        );
        drop(model);
        Ok(())
    }

    /// Device bytes the model's recurrent pools hold (K/V grows on first use).
    #[cfg(feature = "cuda")]
    fn cache_bytes(model: &ModelWeights) -> Result<u64> {
        let cache = model.cache.hybrid();
        let bytes = |t: &Tensor| (t.elem_count() * t.dtype().size_in_bytes()) as u64;
        Ok(cache
            .caches
            .iter()
            .filter_map(|c| c.as_recurrent_pool())
            .map(|p| bytes(&p.conv_state) + bytes(&p.recurrent_state))
            .sum())
    }

    /// Layers 0-3 of the real snapshot one at a time, each over [16, 7, 1] and dropped before
    /// the next loads, then the head: the streams after each layer and the logits.
    #[test]
    #[ignore = "reads the Qwen3.8-Flash-Next snapshot; needs a CUDA device"]
    fn golden_chain() -> Result<()> {
        let g = gpu(1.55);
        let dev = g.dev.clone();
        let cfg = config(&snapshot());
        let props = cfg.props()?;
        let text = cfg.text();
        let files = weights(&snapshot());
        let lm = snapshot_vb(&dev)?.pp("model.language_model");
        let rotary = Arc::new(Qwen3VLRotaryEmbedding::new(
            props.rope_freq_base,
            props.rot_dim,
            &dev,
            props.mrope_section.clone(),
        )?);
        let layers = 4;
        let attention = |i: usize| text.attention(i);
        let gdn = RecurrentLayerConfig {
            conv_dim: 2 * props.num_k_heads * props.head_k_dim
                + props.num_v_heads * props.head_v_dim,
            conv_width: props.conv_kernel,
            state_dims: vec![props.num_v_heads, props.head_k_dim, props.head_v_dim],
            conv_dtype: DType::BF16,
            state_dtype: DType::F32,
        };
        let side = RecurrentLayerConfig {
            conv_dim: text.hc_count * text.hidden_size,
            conv_width: (text.ple_conv_kernel_size - 1) * text.ngram_size,
            state_dims: vec![],
            conv_dtype: DType::BF16,
            state_dtype: DType::BF16,
        };
        let types: Vec<_> = (0..layers)
            .map(|i| {
                if attention(i) {
                    HybridLayerType::Attention
                } else {
                    HybridLayerType::Recurrent
                }
            })
            .collect();
        let mut pools = vec![
            gdn;
            types
                .iter()
                .filter(|t| **t == HybridLayerType::Recurrent)
                .count()
        ];
        pools.push(side);
        let mut cache = HybridCache::new(
            HybridCacheConfig {
                layer_types: types,
                max_seq_len: props.max_seq_len,
                pools,
                side_kv: 0,
                lazy_recurrent_from: None,
            },
            &dev,
        )
        .map_err(|e| hanzo_ml::Error::Msg(e.to_string()))?;
        let slot = cache.allocate_seq().expect("slot");
        let toks = crate::models::zen6::tests::tokens();
        let mut x = expand(
            &fixture("embed").to_device(&dev)?.unsqueeze(0)?,
            text.hc_count,
        )?;
        for i in 0..layers {
            let layer = Layer::new(
                i,
                &lm.pp(format!("layers.{i}")),
                "model.language_model",
                false,
                &cfg,
                &files,
                rotary.clone(),
                AttentionImplementation::Eager,
                DType::BF16,
                true,
            )?;
            let mut outs = vec![];
            let mut at = 0;
            for len in CHUNKS {
                let xi = x.narrow(1, at, len)?;
                let ids = Tensor::new(&toks[at..at + len], &dev)?.unsqueeze(0)?;
                let offsets = [at];
                let mask = CausalMasker.make_causal_mask(
                    &ids,
                    &&offsets[..] as &dyn PastKvLenCache,
                    DType::BF16,
                    &CausalMaskConfig::gguf(),
                )?;
                let mask = DeviceMappedMask::from_single(mask);
                let cos_sin = text_mrope(&rotary, &dev, &offsets, len, DType::BF16, None)?;
                let g = match &layer.ngram {
                    Some(ng) => Some(ng.embed(
                        &[toks[at.saturating_sub(2)..at].to_vec()],
                        &[toks[at..at + len].to_vec()],
                        &dev,
                    )?),
                    None => None,
                };
                let slots = move || Ok(PoolSlots::One { slot, offset: at });
                let mut step = Step {
                    cache: &mut cache,
                    slots: &slots,
                    trail: false,
                    mask: &mask,
                    cos_sin: &cos_sin,
                    paged: None,
                    kv_layer: 0,
                    ngram: g.as_ref(),
                    side: layers,
                    index: None,
                    capture_attn_in: None,
                    tap_mid: None,
                    tap_block: None,
                    overlay_selection: None,
                    router_bias: None,
                    adapters: &[],
                    deltas: &[],
                    active_rows: None,
                    zen8_ttt: None,
                };
                let (xi_out, pend) = layer.forward(i, xi, None, &mut step)?;
                outs.push(crate::models::hyper::flush_pending(xi_out, pend)?);
                at += len;
            }
            x = Tensor::cat(&outs, 1)?;
            let want = fixture(&format!("l{}.x", i + 1));
            assert_close(
                &format!("streams after layer {i}"),
                &x.reshape((24, ()))?,
                &want,
                Tol::most(8.0, 0.99, 0.9995),
            );
            drop(layer);
        }
        let head = Mixer::new(
            &lm.pp("hyper_connection_mixer"),
            text.hc_count,
            props.rms_norm_eps,
        )?;
        let h = head.mix(&head.norm(&x)?)?.squeeze(0)?;
        assert_close("head.h", &h, &fixture("head.h"), Tol::ulps(4.0));
        let w = rows("lm_head.weight", 0..8192).to_device(&dev)?;
        let lm_head = hanzo_quant::UnquantLinear::new(
            hanzo_quant::QuantMethodConfig::Unquantized(hanzo_nn::Linear::new(w, None)),
        )?;
        let logits = lm_head.forward(&h)?;
        assert_close(
            "head.logits",
            &logits,
            &fixture("head.logits"),
            Tol::ulps(4.0),
        );
        Ok(())
    }

    /// `can_use_decode_graph` stays off on offset 0 and batch > 1, while accepting 100% of
    /// single-sequence decode steps (`offset >= 1`), including QSA group-closing boundaries
    /// (`(offset + 1) % ratio == 0`) and post-budget sparse steps (`offset + 1 > width`).
    #[test]
    fn zen6_decode_graph_eligibility_respects_qsa_boundaries() -> Result<()> {
        let bytes = gguf(7)?;
        let m = model(&bytes)?;
        // Fixture QSA: ratio = 4, blocks = 2 -> width = 2 * 4 + 3 = 11.
        assert!(!m.can_use_decode_graph(&[]));
        assert!(!m.can_use_decode_graph(&[1, 2]));
        assert!(!m.can_use_decode_graph(&[0]));
        assert!(m.can_use_decode_graph(&[1]));
        assert!(m.can_use_decode_graph(&[2]));
        // offset 3 closes group 0 ((3 + 1) % 4 == 0) -> graph-eligible
        assert!(m.can_use_decode_graph(&[3]));
        assert!(m.can_use_decode_graph(&[4]));
        assert!(m.can_use_decode_graph(&[5]));
        assert!(m.can_use_decode_graph(&[6]));
        // offset 7 closes group 1 -> graph-eligible
        assert!(m.can_use_decode_graph(&[7]));
        assert!(m.can_use_decode_graph(&[8]));
        assert!(m.can_use_decode_graph(&[9]));
        assert!(m.can_use_decode_graph(&[10]));
        // offset 11..2055: sparse QSA (> width) -> graph-eligible
        assert!(m.can_use_decode_graph(&[11]));
        assert!(m.can_use_decode_graph(&[12]));
        assert!(m.can_use_decode_graph(&[20]));
        assert!(m.can_use_decode_graph(&[2051]));
        assert_eq!(m.active_recurrent_slot(), Some(0));
        Ok(())
    }

    /// End-to-end CUDA decode graph qualification for `ModelWeights` (Zen 7):
    /// captures and replays single-token decode steps (refreshing `input_ids`, `ngram_embed`,
    /// `slot_mappings`, `context_lens`, `block_tables`, and `rope_positions` in place), falls
    /// back eagerly on QSA group-closing boundaries (`ratio = 4`) and past `width`, and verifies
    /// exact greedy token parity + bounded logit error across 24 consecutive decode steps crossing
    /// multiple QSA groups and a KV block boundary.
    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_zen6_decode_graph_multi_step_parity() -> Result<()> {
        use crate::pipeline::cuda_graph::{
            capture_cuda_graph_with_output, CudaDecodeGraphKey, CudaDecodeGraphMetadataBuffers,
        };
        use hanzo_ml::{Var, D};

        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };

        // CUDA-valid head dims (64) and QSA budget (top_k = 16, ratio = 4 -> width = 19).
        const C_VOCAB: usize = 32;
        const C_HIDDEN: usize = 64;
        const C_STREAMS: usize = 2;
        const C_RANK: usize = 8;
        const C_HEADS: usize = 4;
        const C_KV_HEADS: usize = 2;
        const C_HEAD_DIM: usize = 64;
        const C_GDN_V_HEADS: usize = 2;
        const C_GDN_DIM: usize = 64;
        const C_EXPERTS: usize = 4;
        const C_FFN: usize = 64;
        const C_INDEX_HEADS: usize = 2;
        const C_INDEX_DIM: usize = 64;
        const C_TOP_K: usize = 16;
        const C_RATIO: usize = 4;
        const BLOCK_SIZE: usize = 16;
        const NUM_BLOCKS: usize = 4;

        let build_cuda_zen6_gguf = |seed: u64| -> Result<Vec<u8>> {
            use gguf_file::Value::{Array, F32, I32, U32, U64};
            let i32s = |v: &[i32]| Array(v.iter().map(|&x| I32(x)).collect());
            let u64s = |v: &[u64]| Array(v.iter().map(|&x| U64(x)).collect());
            let n = |x: usize| U32(x as u32);
            let md: HashMap<String, gguf_file::Value> = [
                ("attention.head_count", n(C_HEADS)),
                ("attention.head_count_kv", n(C_KV_HEADS)),
                ("attention.key_length", n(C_HEAD_DIM)),
                ("attention.value_length", n(C_HEAD_DIM)),
                ("attention.layer_norm_rms_epsilon", F32(1e-6)),
                ("attention.indexer.head_count", n(C_INDEX_HEADS)),
                ("attention.indexer.key_length", n(C_INDEX_DIM)),
                ("attention.indexer.top_k", n(C_TOP_K)),
                (
                    "attention.compress_ratios",
                    i32s(&[0, 0, 0, C_RATIO as i32]),
                ),
                ("block_count", n(4)),
                ("context_length", n(64)),
                ("embedding_length", n(C_HIDDEN)),
                ("expert_count", n(C_EXPERTS)),
                ("expert_feed_forward_length", n(C_FFN)),
                ("expert_shared_feed_forward_length", n(C_FFN)),
                ("expert_used_count", n(2)),
                ("full_attention_interval", n(4)),
                ("hyper_connection.count", n(C_STREAMS)),
                ("ple.layers", i32s(&[1])),
                ("ple.ngram_size", n(MULT.len())),
                ("ple.heads_per_ngram", n(2)),
                ("ple.eos_token_id", U32(EOS)),
                ("ple.layer_multipliers", u64s(&MULT)),
                ("ple.head_offsets", u64s(&OFFSET)),
                ("ple.head_vocab_sizes", u64s(&SIZE)),
                ("rope.dimension_count", n(16)),
                ("rope.dimension_sections", i32s(&[4, 2, 2, 0])),
                ("rope.freq_base", F32(10_000.0)),
                ("ssm.conv_kernel", n(CONV)),
                ("ssm.group_count", n(1)),
                ("ssm.inner_size", n(C_GDN_V_HEADS * C_GDN_DIM)),
                ("ssm.state_size", n(C_GDN_DIM)),
                ("ssm.time_step_rank", n(C_GDN_V_HEADS)),
            ]
            .into_iter()
            .map(|(k, v)| (format!("{ARCH}.{k}"), v))
            .collect();

            let mut rng = StdRng::seed_from_u64(seed);
            let width = C_STREAMS * C_HIDDEN;
            let embed_w = SIZE.len() * ROW;
            let table_rows = (OFFSET[3] + SIZE[3]) as usize;
            let mut specs: Vec<(String, Vec<usize>, GgmlDType, f32)> = vec![
                (
                    "token_embd.weight".into(),
                    vec![C_VOCAB, C_HIDDEN],
                    GgmlDType::F32,
                    0.0,
                ),
                (
                    "output.weight".into(),
                    vec![C_VOCAB, C_HIDDEN],
                    GgmlDType::F32,
                    0.0,
                ),
                (
                    "output_hc_norm.weight".into(),
                    vec![width],
                    GgmlDType::F32,
                    1.0,
                ),
                (
                    "output_hc_down.weight".into(),
                    vec![C_RANK, width],
                    GgmlDType::F32,
                    0.0,
                ),
                (
                    "output_hc_up.weight".into(),
                    vec![width, C_RANK],
                    GgmlDType::F32,
                    0.0,
                ),
                (
                    "per_layer_token_embd.weight".into(),
                    vec![table_rows, ROW],
                    GgmlDType::F32,
                    0.0,
                ),
            ];
            for i in 0..4usize {
                let b = |name: &str, shape: &[usize]| (format!("blk.{i}.{name}"), shape.to_vec());
                for p in ["hc_attn", "hc_ffn"] {
                    specs.push((
                        b(&format!("{p}_norm.weight"), &[width]).0,
                        vec![width],
                        GgmlDType::F32,
                        1.0,
                    ));
                    specs.push((
                        b(&format!("{p}_down.weight"), &[C_RANK, width]).0,
                        vec![C_RANK, width],
                        GgmlDType::F32,
                        0.0,
                    ));
                    specs.push((
                        b(&format!("{p}_up.weight"), &[width, C_RANK]).0,
                        vec![width, C_RANK],
                        GgmlDType::F32,
                        0.0,
                    ));
                    specs.push((
                        b(&format!("{p}_inject.weight"), &[C_STREAMS, width]).0,
                        vec![C_STREAMS, width],
                        GgmlDType::F32,
                        0.0,
                    ));
                }
                if i == 1 {
                    specs.push((
                        b("ple_key.weight", &[width, embed_w]).0,
                        vec![width, embed_w],
                        GgmlDType::F32,
                        0.0,
                    ));
                    specs.push((
                        b("ple_value.weight", &[C_HIDDEN, embed_w]).0,
                        vec![C_HIDDEN, embed_w],
                        GgmlDType::F32,
                        0.0,
                    ));
                    specs.push((
                        b("ple_norm_query.weight", &[width]).0,
                        vec![width],
                        GgmlDType::F32,
                        1.0,
                    ));
                    specs.push((
                        b("ple_norm_key.weight", &[width]).0,
                        vec![width],
                        GgmlDType::F32,
                        1.0,
                    ));
                    specs.push((
                        b("ple_norm_conv.weight", &[width]).0,
                        vec![width],
                        GgmlDType::F32,
                        1.0,
                    ));
                    specs.push((
                        b("ple_conv1d.weight", &[width, CONV]).0,
                        vec![width, CONV],
                        GgmlDType::F32,
                        0.0,
                    ));
                }
                if i == 3 {
                    specs.push((
                        b("attn_q.weight", &[2 * C_HEADS * C_HEAD_DIM, C_HIDDEN]).0,
                        vec![2 * C_HEADS * C_HEAD_DIM, C_HIDDEN],
                        GgmlDType::F32,
                        0.0,
                    ));
                    specs.push((
                        b("attn_k.weight", &[C_KV_HEADS * C_HEAD_DIM, C_HIDDEN]).0,
                        vec![C_KV_HEADS * C_HEAD_DIM, C_HIDDEN],
                        GgmlDType::F32,
                        0.0,
                    ));
                    specs.push((
                        b("attn_v.weight", &[C_KV_HEADS * C_HEAD_DIM, C_HIDDEN]).0,
                        vec![C_KV_HEADS * C_HEAD_DIM, C_HIDDEN],
                        GgmlDType::F32,
                        0.0,
                    ));
                    specs.push((
                        b("attn_output.weight", &[C_HIDDEN, C_HEADS * C_HEAD_DIM]).0,
                        vec![C_HIDDEN, C_HEADS * C_HEAD_DIM],
                        GgmlDType::F32,
                        0.0,
                    ));
                    specs.push((
                        b("attn_q_norm.weight", &[C_HEAD_DIM]).0,
                        vec![C_HEAD_DIM],
                        GgmlDType::F32,
                        1.0,
                    ));
                    specs.push((
                        b("attn_k_norm.weight", &[C_HEAD_DIM]).0,
                        vec![C_HEAD_DIM],
                        GgmlDType::F32,
                        1.0,
                    ));
                    specs.push((
                        b(
                            "indexer.q_proj.weight",
                            &[C_INDEX_HEADS * C_INDEX_DIM, C_HIDDEN],
                        )
                        .0,
                        vec![C_INDEX_HEADS * C_INDEX_DIM, C_HIDDEN],
                        GgmlDType::F32,
                        0.0,
                    ));
                    specs.push((
                        b("indexer.k_proj.weight", &[C_INDEX_DIM, C_HIDDEN]).0,
                        vec![C_INDEX_DIM, C_HIDDEN],
                        GgmlDType::F32,
                        0.0,
                    ));
                    specs.push((
                        b("indexer.q_norm.weight", &[C_INDEX_DIM]).0,
                        vec![C_INDEX_DIM],
                        GgmlDType::F32,
                        1.0,
                    ));
                    specs.push((
                        b("indexer.k_norm.weight", &[C_INDEX_DIM]).0,
                        vec![C_INDEX_DIM],
                        GgmlDType::F32,
                        1.0,
                    ));
                } else {
                    let qkv = 2 * C_GDN_DIM + C_GDN_V_HEADS * C_GDN_DIM;
                    specs.push((
                        b("attn_qkv.weight", &[qkv, C_HIDDEN]).0,
                        vec![qkv, C_HIDDEN],
                        GgmlDType::F32,
                        0.0,
                    ));
                    specs.push((
                        b("attn_gate.weight", &[C_GDN_V_HEADS * C_GDN_DIM, C_HIDDEN]).0,
                        vec![C_GDN_V_HEADS * C_GDN_DIM, C_HIDDEN],
                        GgmlDType::F32,
                        0.0,
                    ));
                    specs.push((
                        b("ssm_alpha.weight", &[C_GDN_V_HEADS, C_HIDDEN]).0,
                        vec![C_GDN_V_HEADS, C_HIDDEN],
                        GgmlDType::F32,
                        0.0,
                    ));
                    specs.push((
                        b("ssm_beta.weight", &[C_GDN_V_HEADS, C_HIDDEN]).0,
                        vec![C_GDN_V_HEADS, C_HIDDEN],
                        GgmlDType::F32,
                        0.0,
                    ));
                    specs.push((
                        b("ssm_a", &[C_GDN_V_HEADS]).0,
                        vec![C_GDN_V_HEADS],
                        GgmlDType::F32,
                        -0.5,
                    ));
                    specs.push((
                        b("ssm_dt.bias", &[C_GDN_V_HEADS]).0,
                        vec![C_GDN_V_HEADS],
                        GgmlDType::F32,
                        0.0,
                    ));
                    specs.push((
                        b("ssm_conv1d.weight", &[qkv, CONV]).0,
                        vec![qkv, CONV],
                        GgmlDType::F32,
                        0.0,
                    ));
                    specs.push((
                        b("ssm_norm.weight", &[C_GDN_DIM]).0,
                        vec![C_GDN_DIM],
                        GgmlDType::F32,
                        1.0,
                    ));
                    specs.push((
                        b("ssm_out.weight", &[C_HIDDEN, C_GDN_V_HEADS * C_GDN_DIM]).0,
                        vec![C_HIDDEN, C_GDN_V_HEADS * C_GDN_DIM],
                        GgmlDType::F32,
                        0.0,
                    ));
                }
                specs.push((
                    b("ffn_gate_inp.weight", &[C_EXPERTS, C_HIDDEN]).0,
                    vec![C_EXPERTS, C_HIDDEN],
                    GgmlDType::F32,
                    0.0,
                ));
                specs.push((
                    b("ffn_gate_exps.weight", &[C_EXPERTS, C_FFN, C_HIDDEN]).0,
                    vec![C_EXPERTS, C_FFN, C_HIDDEN],
                    GgmlDType::Q8_0,
                    0.0,
                ));
                specs.push((
                    b("ffn_up_exps.weight", &[C_EXPERTS, C_FFN, C_HIDDEN]).0,
                    vec![C_EXPERTS, C_FFN, C_HIDDEN],
                    GgmlDType::Q8_0,
                    0.0,
                ));
                specs.push((
                    b("ffn_down_exps.weight", &[C_EXPERTS, C_HIDDEN, C_FFN]).0,
                    vec![C_EXPERTS, C_HIDDEN, C_FFN],
                    GgmlDType::Q8_0,
                    0.0,
                ));
                specs.push((
                    b("ffn_gate_shexp.weight", &[C_FFN, C_HIDDEN]).0,
                    vec![C_FFN, C_HIDDEN],
                    GgmlDType::F32,
                    0.0,
                ));
                specs.push((
                    b("ffn_up_shexp.weight", &[C_FFN, C_HIDDEN]).0,
                    vec![C_FFN, C_HIDDEN],
                    GgmlDType::F32,
                    0.0,
                ));
                specs.push((
                    b("ffn_down_shexp.weight", &[C_HIDDEN, C_FFN]).0,
                    vec![C_HIDDEN, C_FFN],
                    GgmlDType::F32,
                    0.0,
                ));
                specs.push((
                    b("ffn_gate_inp_shexp.weight", &[1, C_HIDDEN]).0,
                    vec![1, C_HIDDEN],
                    GgmlDType::F32,
                    0.0,
                ));
            }
            let quantized: Vec<(String, QTensor)> = specs
                .into_iter()
                .map(|(name, shape, dt, shift)| {
                    let count: usize = shape.iter().product();
                    let data: Vec<f32> = (0..count)
                        .map(|_| shift + rng.random_range(-0.15f32..0.15))
                        .collect();
                    let t = Tensor::from_vec(data, shape, &Device::Cpu)?;
                    Ok((name, QTensor::quantize(&t, dt)?))
                })
                .collect::<Result<_>>()?;
            let arch = gguf_file::Value::String(ARCH.into());
            let mut kv: Vec<(&str, &gguf_file::Value)> = vec![("general.architecture", &arch)];
            kv.extend(md.iter().map(|(k, v)| (k.as_str(), v)));
            let named: Vec<(&str, &QTensor)> =
                quantized.iter().map(|(n, t)| (n.as_str(), t)).collect();
            let mut file = Cursor::new(Vec::new());
            gguf_file::write(&mut file, &kv, &named)?;
            Ok(file.into_inner())
        };

        let bytes = build_cuda_zen6_gguf(0x2e06_c0da)?;
        let load_cuda_model = || -> Result<(ModelWeights, Vec<(Tensor, Tensor)>)> {
            let mut file = Cursor::new(bytes.clone());
            let mut readers = [&mut file];
            let ct = Content::from_readers(&mut readers)?;
            let model = ModelWeights::from_gguf(
                ct,
                &dev,
                Box::new(DummyDeviceMapper {
                    nm_device: dev.clone(),
                }),
                AttentionImplementation::PagedAttention,
                DType::BF16,
            )?;
            {
                let mut cache = model.cache.hybrid();
                let slot = cache.allocate_seq().expect("recurrent slot") as u32;
                cache.set_state_indices(Some(Tensor::new(&[slot], &dev)?));
                cache.set_state_indices_host(Some(vec![slot]));
            }
            let x = 16 / DType::BF16.size_in_bytes();
            let main_kv = (
                Tensor::zeros(
                    (NUM_BLOCKS, C_KV_HEADS, C_HEAD_DIM / x, BLOCK_SIZE, x),
                    DType::BF16,
                    &dev,
                )?,
                Tensor::zeros(
                    (NUM_BLOCKS, C_KV_HEADS, C_HEAD_DIM, BLOCK_SIZE),
                    DType::BF16,
                    &dev,
                )?,
            );
            let index_kv = (
                Tensor::zeros(
                    (NUM_BLOCKS, 1, C_INDEX_DIM / x, BLOCK_SIZE, x),
                    DType::BF16,
                    &dev,
                )?,
                Tensor::zeros((NUM_BLOCKS, 1, C_INDEX_DIM, BLOCK_SIZE), DType::BF16, &dev)?,
            );
            Ok((model, vec![main_kv, index_kv]))
        };

        let (eager_model, eager_kv) = load_cuda_model()?;
        let (graph_model, graph_kv) = load_cuda_model()?;
        let loc = dev.location();

        let make_meta = |offset: usize, seq: usize| -> Result<PagedAttentionInputMetadata> {
            let mut meta = PagedAttentionInputMetadata::dummy(&dev)?;
            meta.block_size = Some(BLOCK_SIZE);
            meta.is_first_prompt_chunk = offset == 0;
            let slots: Vec<i64> = (offset..offset + seq).map(|p| p as i64).collect();
            meta.slot_mappings = HashMap::from([(loc, Tensor::from_vec(slots, (1, seq), &dev)?)]);
            let ctx = offset + seq;
            let used_blocks = ctx.div_ceil(BLOCK_SIZE);
            let bt_u32: Vec<u32> = (0..used_blocks as u32).collect();
            let bt_usize: Vec<usize> = (0..used_blocks).collect();
            meta.block_tables = Some(HashMap::from([(
                loc,
                Tensor::from_vec(bt_u32, (1, used_blocks), &dev)?,
            )]));
            meta.block_tables_row0_cpu = Some(Arc::new(bt_usize));
            meta.context_lens = Some(HashMap::from([(
                loc,
                Tensor::from_vec(vec![ctx as u32], 1, &dev)?,
            )]));
            meta.max_context_len = Some(ctx);
            meta.paged_context_lens_cpu = Some(vec![ctx]);
            Ok(meta)
        };

        let prefill_toks: Vec<u32> = vec![1, 5, 11, 3, 7];
        let prefill_ids = Tensor::from_vec(prefill_toks.clone(), (1, prefill_toks.len()), &dev)?;
        let prefill_meta = make_meta(0, prefill_toks.len())?;
        let eager_p = eager_model.forward(
            &prefill_ids,
            &[vec![]],
            &[0],
            vec![(prefill_toks.len() - 1, 1)],
            Some((eager_kv.clone(), &prefill_meta)),
        )?;
        let graph_p = graph_model.forward(
            &prefill_ids,
            &[vec![]],
            &[0],
            vec![(prefill_toks.len() - 1, 1)],
            Some((graph_kv.clone(), &prefill_meta)),
        )?;
        dev.synchronize()?;
        let mut next_tok = eager_p.argmax(D::Minus1)?.flatten_all()?.to_vec1::<u32>()?[0];
        assert_eq!(
            next_tok,
            graph_p.argmax(D::Minus1)?.flatten_all()?.to_vec1::<u32>()?[0],
            "prefill argmax mismatch"
        );

        let mut history = prefill_toks;
        struct GraphEntry {
            key: CudaDecodeGraphKey,
            graph: crate::pipeline::cuda_graph::CudaGraphHandle,
            input_ids: Var,
            ngram_embed: Var,
            meta_buffers: CudaDecodeGraphMetadataBuffers,
            _meta: PagedAttentionInputMetadata,
            logits: Tensor,
        }
        let mut entries: Vec<GraphEntry> = Vec::new();
        let mut captures = 0usize;
        let mut replays = 0usize;
        let mut eager_fallbacks = 0usize;
        let Device::Cuda(cuda_dev) = &dev else {
            unreachable!();
        };

        // Decode 24 consecutive tokens (positions 5..29): crosses QSA group closes at 7,11,15,19,23,27,
        // crosses KV block boundary at 16, and transitions from dense (<=19) to sparse QSA (>19).
        // Every single step must stay inside CUDA decode graphs (0 eager bailouts).
        for step in 0..24usize {
            let pos = history.len();
            let prior = vec![history[pos.saturating_sub(2)..pos].to_vec()];
            let ids = Tensor::from_vec(vec![next_tok], (1, 1), &dev)?;
            let mut meta = make_meta(pos, 1)?;
            meta.decode_tokens_cpu = Some(vec![next_tok]);

            let eager_logits = eager_model.forward(
                &ids,
                &prior,
                &[pos],
                vec![(0, 1)],
                Some((eager_kv.clone(), &meta)),
            )?;
            dev.synchronize()?;

            let graph_logits = if graph_model.can_use_decode_graph(&[pos]) {
                let qsa_cfg = graph_model.qsa_config();
                let key = CudaDecodeGraphKey::new(&ids, &meta, BLOCK_SIZE)?
                    .with_recurrent_slot(graph_model.active_recurrent_slot())
                    .with_recurrent_pool_gen(graph_model.recurrent_pool_generation())
                    .with_qsa_mode(qsa_cfg, &[pos], &meta, BLOCK_SIZE);
                let embed = graph_model.compute_decode_ngram_embed_pinned_with_host(
                    &prior,
                    &ids,
                    meta.decode_tokens_cpu.as_deref(),
                    None,
                    &crate::memory::RequestMemoryScope::all(),
                )?;
                if let Some(idx) = entries.iter().position(|e| e.key == key) {
                    let entry = &mut entries[idx];
                    entry.input_ids.set(&ids)?;
                    entry.ngram_embed.set(&embed)?;
                    entry.meta_buffers.copy_from(&meta, &[pos])?;
                    entry.graph.launch()?;
                    graph_model.advance_hybrid_seqlen_offset(&[pos], 1);
                    replays += 1;
                    entry.logits.clone()
                } else {
                    let (meta_buffers, rebound_meta) =
                        CudaDecodeGraphMetadataBuffers::new_with_qsa(
                            &meta,
                            &[pos],
                            BLOCK_SIZE,
                            qsa_cfg,
                        )?;
                    let _htod = cuda_dev.enable_cuda_graph_htod_cache();
                    let warmup = graph_model.forward_decode_graph(
                        &ids,
                        &embed,
                        &[pos],
                        vec![(0, 1)],
                        Some((graph_kv.clone(), &rebound_meta)),
                    )?;
                    dev.synchronize()?;

                    let input_var = Var::from_tensor(&ids)?;
                    let embed_var = Var::from_tensor(&embed)?;
                    let g_ids = input_var.as_detached_tensor();
                    let g_embed = embed_var.as_detached_tensor();
                    let (graph, logits) = capture_cuda_graph_with_output(&dev, &warmup, || {
                        graph_model.forward_decode_graph(
                            &g_ids,
                            &g_embed,
                            &[pos],
                            vec![(0, 1)],
                            Some((graph_kv.clone(), &rebound_meta)),
                        )
                    })?;
                    entries.push(GraphEntry {
                        key,
                        graph,
                        input_ids: input_var,
                        ngram_embed: embed_var,
                        meta_buffers,
                        _meta: rebound_meta,
                        logits,
                    });
                    captures += 1;
                    warmup
                }
            } else {
                eager_fallbacks += 1;
                graph_model.forward(
                    &ids,
                    &prior,
                    &[pos],
                    vec![(0, 1)],
                    Some((graph_kv.clone(), &meta)),
                )?
            };
            dev.synchronize()?;

            let e_vec = eager_logits
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let g_vec = graph_logits
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let max_diff = e_vec
                .iter()
                .zip(&g_vec)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let e_tok = eager_logits
                .argmax(D::Minus1)?
                .flatten_all()?
                .to_vec1::<u32>()?[0];
            let g_tok = graph_logits
                .argmax(D::Minus1)?
                .flatten_all()?
                .to_vec1::<u32>()?[0];
            assert_eq!(
                g_tok, e_tok,
                "Zen6 CUDA decode graph token mismatch at step {step} (pos={pos}): graph={g_tok} eager={e_tok} max_diff={max_diff}"
            );
            assert!(
                max_diff < 2e-2,
                "Zen6 CUDA decode graph logit divergence at step {step} (pos={pos}): max_diff={max_diff}"
            );
            history.push(next_tok);
            next_tok = e_tok;
        }
        assert_eq!(
            eager_fallbacks, 0,
            "expected 0 eager bailouts across all 24 decode steps (dense + group-close + sparse)"
        );
        assert!(
            captures >= 4,
            "expected >=4 captures across dense/closing/sparse phases, got {captures}"
        );
        assert!(
            replays >= 12,
            "expected >=12 CUDA graph replays across 24 decode steps, got {replays}"
        );

        // Mounted-bank CUDA decode-graph qualification:
        // 1. Constant Int8 overlay bank stays capture-safe and matches eager CUDA across decode
        //    replays when keyed on `overlay_rev` and staged with `compute_decode_ngram_embed_pinned`.
        // 2. Mounting a contextual or `value_proj_delta` bank forces `can_use_decode_graph == false`
        //    (safe eager GPU-native execution with zero capture hazard).
        {
            use crate::memory::{
                LowRankWeightDelta, MemoryBank, MoDEGate, RequestMemoryScope, RowQuant,
            };
            let (eager_m, eager_kv2) = load_cuda_model()?;
            let (graph_m, graph_kv2) = load_cuda_model()?;
            let hw = eager_m.ple_head_width()?;
            let mut bank = MemoryBank::new(
                "cuda-graph-const",
                "tenant/cuda",
                hw,
                RowQuant::Int8,
                MoDEGate::Constant { gain: 1.0 },
            );
            for r in 0..24u32 {
                bank.insert_row(r, &vec![0.4f32; hw])?;
            }
            eager_m
                .memory_overlay()
                .expect("overlay")
                .mount(bank.clone())?;
            graph_m.memory_overlay().expect("overlay").mount(bank)?;
            assert!(graph_m.can_use_decode_graph(&[5]));

            let scope = RequestMemoryScope::namespaces(["tenant/cuda"]);
            let snap = graph_m.memory_overlay_snapshot()?.expect("pinned snapshot");
            assert_eq!(snap.rev, 1);

            let p_toks: Vec<u32> = vec![1, 5, 11, 3, 7];
            let p_ids = Tensor::from_vec(p_toks.clone(), (1, p_toks.len()), &dev)?;
            let p_meta = make_meta(0, p_toks.len())?;
            let e_p = eager_m.forward_with_scope(
                &p_ids,
                &[vec![]],
                &[0],
                vec![(p_toks.len() - 1, 1)],
                Some((eager_kv2.clone(), &p_meta)),
                &scope,
                Some(Arc::clone(&snap)),
            )?;
            let g_p = graph_m.forward_with_scope(
                &p_ids,
                &[vec![]],
                &[0],
                vec![(p_toks.len() - 1, 1)],
                Some((graph_kv2.clone(), &p_meta)),
                &scope,
                Some(Arc::clone(&snap)),
            )?;
            dev.synchronize()?;
            let mut tok = e_p.argmax(D::Minus1)?.flatten_all()?.to_vec1::<u32>()?[0];
            assert_eq!(
                tok,
                g_p.argmax(D::Minus1)?.flatten_all()?.to_vec1::<u32>()?[0]
            );

            let mut hist = p_toks;
            let mut m_entries: Vec<GraphEntry> = Vec::new();
            let mut m_replays = 0usize;
            for step in 0..6usize {
                let pos = hist.len();
                let prior = vec![hist[pos.saturating_sub(2)..pos].to_vec()];
                let ids = Tensor::from_vec(vec![tok], (1, 1), &dev)?;
                let meta = make_meta(pos, 1)?;
                let e_out = eager_m.forward_with_scope(
                    &ids,
                    &prior,
                    &[pos],
                    vec![(0, 1)],
                    Some((eager_kv2.clone(), &meta)),
                    &scope,
                    Some(Arc::clone(&snap)),
                )?;
                dev.synchronize()?;
                let g_out = if graph_m.can_use_decode_graph(&[pos]) {
                    let qsa_cfg = graph_m.qsa_config();
                    let key = CudaDecodeGraphKey::new(&ids, &meta, BLOCK_SIZE)?
                        .with_recurrent_slot(graph_m.active_recurrent_slot())
                        .with_recurrent_pool_gen(graph_m.recurrent_pool_generation())
                        .with_overlay_rev(snap.rev)
                        .with_qsa_mode(qsa_cfg, &[pos], &meta, BLOCK_SIZE);
                    let embed = graph_m.compute_decode_ngram_embed_pinned(
                        &prior,
                        &ids,
                        Some(&snap),
                        &scope,
                    )?;
                    if let Some(idx) = m_entries.iter().position(|e| e.key == key) {
                        let entry = &mut m_entries[idx];
                        entry.input_ids.set(&ids)?;
                        entry.ngram_embed.set(&embed)?;
                        entry.meta_buffers.copy_from(&meta, &[pos])?;
                        entry.graph.launch()?;
                        graph_m.advance_hybrid_seqlen_offset(&[pos], 1);
                        m_replays += 1;
                        entry.logits.clone()
                    } else {
                        let (meta_buffers, rebound_meta) =
                            CudaDecodeGraphMetadataBuffers::new_with_qsa(
                                &meta,
                                &[pos],
                                BLOCK_SIZE,
                                qsa_cfg,
                            )?;
                        let _htod = cuda_dev.enable_cuda_graph_htod_cache();
                        let warmup = graph_m.forward_decode_graph(
                            &ids,
                            &embed,
                            &[pos],
                            vec![(0, 1)],
                            Some((graph_kv2.clone(), &rebound_meta)),
                        )?;
                        dev.synchronize()?;
                        let input_var = Var::from_tensor(&ids)?;
                        let embed_var = Var::from_tensor(&embed)?;
                        let g_ids = input_var.as_detached_tensor();
                        let g_embed = embed_var.as_detached_tensor();
                        let (graph, logits) =
                            capture_cuda_graph_with_output(&dev, &warmup, || {
                                graph_m.forward_decode_graph(
                                    &g_ids,
                                    &g_embed,
                                    &[pos],
                                    vec![(0, 1)],
                                    Some((graph_kv2.clone(), &rebound_meta)),
                                )
                            })?;
                        m_entries.push(GraphEntry {
                            key,
                            graph,
                            input_ids: input_var,
                            ngram_embed: embed_var,
                            meta_buffers,
                            _meta: rebound_meta,
                            logits,
                        });
                        warmup
                    }
                } else {
                    graph_m.forward_with_scope(
                        &ids,
                        &prior,
                        &[pos],
                        vec![(0, 1)],
                        Some((graph_kv2.clone(), &meta)),
                        &scope,
                        Some(Arc::clone(&snap)),
                    )?
                };
                dev.synchronize()?;
                let ev = e_out
                    .to_dtype(DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                let gv = g_out
                    .to_dtype(DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                let md = ev
                    .iter()
                    .zip(&gv)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                let et = e_out.argmax(D::Minus1)?.flatten_all()?.to_vec1::<u32>()?[0];
                let gt = g_out.argmax(D::Minus1)?.flatten_all()?.to_vec1::<u32>()?[0];
                assert_eq!(
                    gt, et,
                    "mounted-bank CUDA graph token mismatch at step {step}: graph={gt} eager={et} max_diff={md}"
                );
                assert!(
                    md < 2e-2,
                    "mounted-bank CUDA graph logit divergence at step {step}: max_diff={md}"
                );
                hist.push(tok);
                tok = et;
            }
            assert!(
                m_replays >= 2,
                "expected >=2 mounted-bank CUDA graph replays, got {m_replays}"
            );

            // Mounting a low-rank value_proj_delta bank must force decode-graph bypass cleanly
            // while executing GPU-native matmul eagerly.
            let mut lr_bank = MemoryBank::new(
                "cuda-lr",
                "tenant/cuda",
                hw,
                RowQuant::F32,
                MoDEGate::Constant { gain: 1.0 },
            );
            lr_bank.value_proj_delta = Some(LowRankWeightDelta {
                rank: 1,
                d_out: C_HIDDEN,
                d_in: hw * 4,
                u: vec![0.05; C_HIDDEN],
                v: vec![0.05; hw * 4],
            });
            graph_m.memory_overlay().expect("overlay").mount(lr_bank)?;
            assert!(
                !graph_m.can_use_decode_graph(&[6]),
                "low-rank value_proj_delta bank must bypass CUDA decode graph capture"
            );
        }

        // Track 1 + Track 3 qualification:
        // 1. Verify Track 1 fused CUDA GGUF MoE counters (`moe_gate_up_silu` and
        //    `moe_down_weighted_combine`) actually executed during full Zen 7 decode.
        // 2. Verify Track 3 graph-safe personalized decode with:
        //    - Active `CompressedDeltaBundle` (`project-alpha`)
        //    - Ordered `DeltaStack` (`domain-coder+project-alpha`)
        //    - Revision update & rollback (automatic `personalization_gen` invalidation + exact restoration)
        {
            use hanzo_quant::{
                CompressedDeltaBundle, CompressedDeltaModule, FactorEncoding, LowRankResidual,
            };
            use std::collections::BTreeMap;

            let perf_now = crate::models::zen7_telemetry::snapshot();
            assert!(
                perf_now.moe_gguf_gate_up_silu_fused > 0,
                "Track 1: expected moe_gguf_gate_up_silu_fused > 0 during Zen 7 CUDA decode"
            );
            assert!(
                perf_now.moe_gguf_down_weighted_combine_fused > 0,
                "Track 1: expected moe_gguf_down_weighted_combine_fused > 0 during Zen 7 CUDA decode"
            );

            let make_bundle = |scale_val: f32| -> Result<Arc<CompressedDeltaBundle>> {
                let rank = 2usize;
                let k_in = C_HEADS * C_HEAD_DIM;
                let module_name = "model.layers.3.self_attn.o_proj".to_string();
                let lr = LowRankResidual::from_slices(
                    &vec![scale_val; C_HIDDEN * rank],
                    &vec![0.25f32; k_in * rank],
                    C_HIDDEN,
                    k_in,
                    rank,
                    1.0,
                    &dev,
                )?;
                let m = CompressedDeltaModule {
                    module_name: module_name.clone(),
                    n_out: C_HIDDEN,
                    k_in,
                    rank,
                    nnz: 0,
                    factor_encoding: FactorEncoding::Bf16,
                    low_rank: lr,
                    sparse: None,
                };
                let mut map = BTreeMap::new();
                map.insert(module_name, m);
                Ok(Arc::new(CompressedDeltaBundle::from_modules(map, 2048)))
            };

            let (mut eager_p_m, eager_p_kv) = load_cuda_model()?;
            let (mut graph_p_m, graph_p_kv) = load_cuda_model()?;

            let proj_v1 = make_bundle(0.35)?;
            let coder_b = make_bundle(-0.20)?;
            let proj_v2 = make_bundle(0.70)?;

            let gen0 = graph_p_m.personalization_generation();
            eager_p_m.mount_compressed_delta_bundle("project-alpha", Arc::clone(&proj_v1));
            eager_p_m.mount_compressed_delta_bundle("domain-coder", Arc::clone(&coder_b));
            graph_p_m.mount_compressed_delta_bundle("project-alpha", Arc::clone(&proj_v1));
            graph_p_m.mount_compressed_delta_bundle("domain-coder", Arc::clone(&coder_b));
            assert!(graph_p_m.personalization_generation() > gen0);

            // Default project delta MUST remain graph-capture eligible!
            eager_p_m.set_default_compressed_delta_bundle(Some("project-alpha".into()));
            graph_p_m.set_default_compressed_delta_bundle(Some("project-alpha".into()));
            assert!(
                graph_p_m.can_use_decode_graph(&[5]),
                "Track 3: active CompressedDeltaBundle must remain CUDA decode-graph eligible"
            );

            // Prefill 5 tokens on both models.
            let p_toks: Vec<u32> = vec![1, 5, 11, 3, 7];
            let p_ids = Tensor::from_vec(p_toks.clone(), (1, p_toks.len()), &dev)?;
            let p_meta = make_meta(0, p_toks.len())?;
            let e_pre = eager_p_m.forward(
                &p_ids,
                &[vec![]],
                &[0],
                vec![(p_toks.len() - 1, 1)],
                Some((eager_p_kv.clone(), &p_meta)),
            )?;
            let g_pre = graph_p_m.forward(
                &p_ids,
                &[vec![]],
                &[0],
                vec![(p_toks.len() - 1, 1)],
                Some((graph_p_kv.clone(), &p_meta)),
            )?;
            dev.synchronize()?;
            let mut tok = e_pre.argmax(D::Minus1)?.flatten_all()?.to_vec1::<u32>()?[0];
            assert_eq!(
                tok,
                g_pre.argmax(D::Minus1)?.flatten_all()?.to_vec1::<u32>()?[0]
            );

            let mut hist = p_toks;
            struct PersGraphEntry {
                key: CudaDecodeGraphKey,
                graph: crate::pipeline::cuda_graph::CudaGraphHandle,
                input_ids: Var,
                ngram_embed: Var,
                meta_buffers: CudaDecodeGraphMetadataBuffers,
                _meta: PagedAttentionInputMetadata,
                _pin: crate::models::zen7_adapters::Zen7PersonalizationPin,
                logits: Tensor,
            }
            let mut p_entries: Vec<PersGraphEntry> = Vec::new();
            let mut p_replays = 0usize;
            let mut p_captures = 0usize;

            // Run 3 phases on the live sequence:
            //   steps 0..8:  single project-alpha delta
            //   steps 8..16: ordered DeltaStack ("domain-coder+project-alpha")
            //   steps 16..20: revision update (project-alpha v2)
            //   steps 20..24: rollback to base (unmounted)
            for step in 0..24usize {
                if step == 8 {
                    eager_p_m
                        .set_default_compressed_delta_stack(&["domain-coder", "project-alpha"]);
                    graph_p_m
                        .set_default_compressed_delta_stack(&["domain-coder", "project-alpha"]);
                } else if step == 16 {
                    eager_p_m.mount_compressed_delta_bundle("project-alpha", Arc::clone(&proj_v2));
                    graph_p_m.mount_compressed_delta_bundle("project-alpha", Arc::clone(&proj_v2));
                    eager_p_m.set_default_compressed_delta_bundle(Some("project-alpha".into()));
                    graph_p_m.set_default_compressed_delta_bundle(Some("project-alpha".into()));
                } else if step == 20 {
                    eager_p_m.set_default_compressed_delta_bundle(None);
                    graph_p_m.set_default_compressed_delta_bundle(None);
                    assert!(eager_p_m.unmount_compressed_delta_bundle("project-alpha"));
                    assert!(graph_p_m.unmount_compressed_delta_bundle("project-alpha"));
                }

                let pos = hist.len();
                let prior = vec![hist[pos.saturating_sub(2)..pos].to_vec()];
                let ids = Tensor::from_vec(vec![tok], (1, 1), &dev)?;
                let mut meta = make_meta(pos, 1)?;
                meta.decode_tokens_cpu = Some(vec![tok]);

                let e_out = eager_p_m.forward(
                    &ids,
                    &prior,
                    &[pos],
                    vec![(0, 1)],
                    Some((eager_p_kv.clone(), &meta)),
                )?;
                dev.synchronize()?;

                assert!(graph_p_m.can_use_decode_graph(&[pos]));
                let pers_pin = graph_p_m.pin_decode_personalization(&[])?;
                let pers_gen = pers_pin.personalization_gen;
                // Evict stale entries immediately when generation bumps (revision update / rollback).
                p_entries.retain(|e| e.key.personalization_gen() == pers_gen);

                let qsa_cfg = graph_p_m.qsa_config();
                let key = CudaDecodeGraphKey::new(&ids, &meta, BLOCK_SIZE)?
                    .with_recurrent_slot(graph_p_m.active_recurrent_slot())
                    .with_recurrent_pool_gen(graph_p_m.recurrent_pool_generation())
                    .with_personalization(pers_pin.personalization_sig, pers_gen)
                    .with_qsa_mode(qsa_cfg, &[pos], &meta, BLOCK_SIZE);
                let ng = graph_p_m.compute_decode_ngram_embed(&prior, &ids)?;

                let g_out = if let Some(idx) = p_entries.iter().position(|e| e.key == key) {
                    let e = &mut p_entries[idx];
                    e.input_ids.set(&ids)?;
                    e.ngram_embed.set(&ng)?;
                    e.meta_buffers.copy_from(&meta, &[pos])?;
                    e.graph.launch()?;
                    graph_p_m.advance_hybrid_seqlen_offset(&[pos], 1);
                    dev.synchronize()?;
                    p_replays += 1;
                    e.logits.clone()
                } else {
                    let (meta_buffers, rebound) = CudaDecodeGraphMetadataBuffers::new_with_qsa(
                        &meta,
                        &[pos],
                        BLOCK_SIZE,
                        qsa_cfg,
                    )?;
                    let _g = cuda_dev.enable_cuda_graph_htod_cache();
                    let warmup = graph_p_m.forward_decode_graph_with_passes_and_adapters(
                        &ids,
                        &ng,
                        &[pos],
                        vec![(0, 1)],
                        Some((graph_p_kv.clone(), &rebound)),
                        &[],
                        &[],
                    )?;
                    dev.synchronize()?;
                    let ids_var = Var::from_tensor(&ids)?;
                    let ng_var = Var::from_tensor(&ng)?;
                    let g_ids = ids_var.as_detached_tensor();
                    let g_ng = ng_var.as_detached_tensor();
                    let (graph, logits) =
                        crate::pipeline::cuda_graph::capture_cuda_graph_with_output(
                            &dev,
                            &warmup,
                            || {
                                graph_p_m.forward_decode_graph_with_passes_and_adapters(
                                    &g_ids,
                                    &g_ng,
                                    &[pos],
                                    vec![(0, 1)],
                                    Some((graph_p_kv.clone(), &rebound)),
                                    &[],
                                    &[],
                                )
                            },
                        )?;
                    p_entries.push(PersGraphEntry {
                        key,
                        graph,
                        input_ids: ids_var,
                        ngram_embed: ng_var,
                        meta_buffers,
                        _meta: rebound,
                        _pin: pers_pin,
                        logits,
                    });
                    p_captures += 1;
                    warmup
                };

                let md = (&e_out.to_dtype(DType::F32)? - &g_out.to_dtype(DType::F32)?)?
                    .abs()?
                    .max_all()?
                    .to_scalar::<f32>()?;
                let et = e_out.argmax(D::Minus1)?.flatten_all()?.to_vec1::<u32>()?[0];
                let gt = g_out.argmax(D::Minus1)?.flatten_all()?.to_vec1::<u32>()?[0];
                assert_eq!(
                    gt, et,
                    "Track 3 personalized CUDA graph token mismatch at step {step}: graph={gt} eager={et} max_diff={md}"
                );
                assert!(
                    md < 2e-2,
                    "Track 3 personalized CUDA graph logit divergence at step {step}: max_diff={md}"
                );
                hist.push(tok);
                tok = et;
            }
            assert!(
                p_replays >= 6,
                "Track 3: expected >=6 personalized CUDA graph replays across delta/stack/v2/rollback, got replays={p_replays} captures={p_captures}"
            );
            eprintln!(
                "[Track1+Track3 Personalized CUDA Decode Graph] moe_gate_up_silu={} moe_down_combine={} | personalized_captures={p_captures} personalized_replays={p_replays} bailouts=0/24",
                perf_now.moe_gguf_gate_up_silu_fused,
                perf_now.moe_gguf_down_weighted_combine_fused,
            );
        }
        Ok(())
    }

    /// Live GB10 CUDA graph-capture parity + latency benchmark at production Zen7 QSA geometry
    /// (`ratio = 4, blocks = 512, top_k = 2048, width = 2051`):
    /// - Prefills 2044 tokens into both eager and graph models.
    /// - Decodes across `offset = 2044..2060` crossing BOTH `ratio == 4` group-close boundaries
    ///   (`2047, 2051, 2055, 2059`) AND the `width == 2051` dense->sparse transition (`2050 -> 2051`)
    ///   with ZERO eager bailouts and exact greedy token parity.
    /// - Runs 64 steady-state sparse decode steps (`offset = 2060..2124`, 16 full 4-phase cycles)
    ///   measuring zero-recapture graph replay vs eager decode `us/step` speedup and parity `max_diff`.
    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_zen6_decode_graph_long_context_qsa_parity_and_speedup() -> Result<()> {
        use crate::pipeline::cuda_graph::{
            capture_cuda_graph_with_output, CudaDecodeGraphKey, CudaDecodeGraphMetadataBuffers,
        };
        use hanzo_ml::{Var, D};

        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };

        // Production Zen7 QSA budget: ratio=4, blocks=512 -> top_k=2048, width=2051.
        const L_VOCAB: usize = 32;
        const L_HIDDEN: usize = 64;
        const L_STREAMS: usize = 2;
        const L_RANK: usize = 8;
        const L_HEADS: usize = 8;
        const L_KV_HEADS: usize = 2;
        const L_HEAD_DIM: usize = 128;
        const L_GDN_V_HEADS: usize = 2;
        const L_GDN_DIM: usize = 64;
        const L_EXPERTS: usize = 4;
        const L_FFN: usize = 64;
        const L_INDEX_HEADS: usize = 4;
        const L_INDEX_DIM: usize = 128;
        const L_TOP_K: usize = 2048;
        const L_RATIO: usize = 4;
        const L_LAYERS: usize = 8;
        const BLOCK_SIZE: usize = 16;
        const BUCKET_BLOCKS: usize = 16; // 256 tokens (CUDA_GRAPH_CONTEXT_BUCKET_TOKENS)
        const NUM_BLOCKS: usize = 144; // 2304 tokens capacity
        const CONTEXT_LEN: usize = NUM_BLOCKS * BLOCK_SIZE;

        let build_long_zen6_gguf = |seed: u64| -> Result<Vec<u8>> {
            use gguf_file::Value::{Array, F32, I32, U32, U64};
            let i32s = |v: &[i32]| Array(v.iter().map(|&x| I32(x)).collect());
            let u64s = |v: &[u64]| Array(v.iter().map(|&x| U64(x)).collect());
            let n = |x: usize| U32(x as u32);
            let ratios: Vec<i32> = (0..L_LAYERS)
                .map(|i| if i % 4 == 3 { L_RATIO as i32 } else { 0 })
                .collect();
            let md: HashMap<String, gguf_file::Value> = [
                ("attention.head_count", n(L_HEADS)),
                ("attention.head_count_kv", n(L_KV_HEADS)),
                ("attention.key_length", n(L_HEAD_DIM)),
                ("attention.value_length", n(L_HEAD_DIM)),
                ("attention.layer_norm_rms_epsilon", F32(1e-6)),
                ("attention.indexer.head_count", n(L_INDEX_HEADS)),
                ("attention.indexer.key_length", n(L_INDEX_DIM)),
                ("attention.indexer.top_k", n(L_TOP_K)),
                ("attention.compress_ratios", i32s(&ratios)),
                ("block_count", n(L_LAYERS)),
                ("context_length", n(CONTEXT_LEN)),
                ("embedding_length", n(L_HIDDEN)),
                ("expert_count", n(L_EXPERTS)),
                ("expert_feed_forward_length", n(L_FFN)),
                ("expert_shared_feed_forward_length", n(L_FFN)),
                ("expert_used_count", n(2)),
                ("full_attention_interval", n(4)),
                ("hyper_connection.count", n(L_STREAMS)),
                ("ple.layers", i32s(&[1])),
                ("ple.ngram_size", n(MULT.len())),
                ("ple.heads_per_ngram", n(2)),
                ("ple.eos_token_id", U32(EOS)),
                ("ple.layer_multipliers", u64s(&MULT)),
                ("ple.head_offsets", u64s(&OFFSET)),
                ("ple.head_vocab_sizes", u64s(&SIZE)),
                ("rope.dimension_count", n(32)),
                ("rope.dimension_sections", i32s(&[8, 4, 4, 0])),
                ("rope.freq_base", F32(10_000.0)),
                ("ssm.conv_kernel", n(CONV)),
                ("ssm.group_count", n(1)),
                ("ssm.inner_size", n(L_GDN_V_HEADS * L_GDN_DIM)),
                ("ssm.state_size", n(L_GDN_DIM)),
                ("ssm.time_step_rank", n(L_GDN_V_HEADS)),
            ]
            .into_iter()
            .map(|(k, v)| (format!("{ARCH}.{k}"), v))
            .collect();

            let mut rng = StdRng::seed_from_u64(seed);
            let width = L_STREAMS * L_HIDDEN;
            let embed_w = SIZE.len() * ROW;
            let table_rows = (OFFSET[3] + SIZE[3]) as usize;
            let mut specs: Vec<(String, Vec<usize>, GgmlDType, f32)> = vec![
                (
                    "token_embd.weight".into(),
                    vec![L_VOCAB, L_HIDDEN],
                    GgmlDType::F32,
                    0.0,
                ),
                (
                    "output.weight".into(),
                    vec![L_VOCAB, L_HIDDEN],
                    GgmlDType::F32,
                    0.0,
                ),
                (
                    "output_hc_norm.weight".into(),
                    vec![width],
                    GgmlDType::F32,
                    1.0,
                ),
                (
                    "output_hc_down.weight".into(),
                    vec![L_RANK, width],
                    GgmlDType::F32,
                    0.0,
                ),
                (
                    "output_hc_up.weight".into(),
                    vec![width, L_RANK],
                    GgmlDType::F32,
                    0.0,
                ),
                (
                    "per_layer_token_embd.weight".into(),
                    vec![table_rows, ROW],
                    GgmlDType::F32,
                    0.0,
                ),
            ];
            for i in 0..L_LAYERS {
                let b = |name: &str| format!("blk.{i}.{name}");
                for p in ["hc_attn", "hc_ffn"] {
                    specs.push((
                        b(&format!("{p}_norm.weight")),
                        vec![width],
                        GgmlDType::F32,
                        1.0,
                    ));
                    specs.push((
                        b(&format!("{p}_down.weight")),
                        vec![L_RANK, width],
                        GgmlDType::F32,
                        0.0,
                    ));
                    specs.push((
                        b(&format!("{p}_up.weight")),
                        vec![width, L_RANK],
                        GgmlDType::F32,
                        0.0,
                    ));
                    specs.push((
                        b(&format!("{p}_inject.weight")),
                        vec![L_STREAMS, width],
                        GgmlDType::F32,
                        0.0,
                    ));
                }
                if i == 1 {
                    specs.push((
                        b("ple_key.weight"),
                        vec![width, embed_w],
                        GgmlDType::F32,
                        0.0,
                    ));
                    specs.push((
                        b("ple_value.weight"),
                        vec![L_HIDDEN, embed_w],
                        GgmlDType::F32,
                        0.0,
                    ));
                    specs.push((b("ple_norm_query.weight"), vec![width], GgmlDType::F32, 1.0));
                    specs.push((b("ple_norm_key.weight"), vec![width], GgmlDType::F32, 1.0));
                    specs.push((b("ple_norm_conv.weight"), vec![width], GgmlDType::F32, 1.0));
                    specs.push((
                        b("ple_conv1d.weight"),
                        vec![width, CONV],
                        GgmlDType::F32,
                        0.0,
                    ));
                }
                if i % 4 == 3 {
                    specs.push((
                        b("attn_q.weight"),
                        vec![2 * L_HEADS * L_HEAD_DIM, L_HIDDEN],
                        GgmlDType::F32,
                        0.0,
                    ));
                    specs.push((
                        b("attn_k.weight"),
                        vec![L_KV_HEADS * L_HEAD_DIM, L_HIDDEN],
                        GgmlDType::F32,
                        0.0,
                    ));
                    specs.push((
                        b("attn_v.weight"),
                        vec![L_KV_HEADS * L_HEAD_DIM, L_HIDDEN],
                        GgmlDType::F32,
                        0.0,
                    ));
                    specs.push((
                        b("attn_output.weight"),
                        vec![L_HIDDEN, L_HEADS * L_HEAD_DIM],
                        GgmlDType::F32,
                        0.0,
                    ));
                    specs.push((
                        b("attn_q_norm.weight"),
                        vec![L_HEAD_DIM],
                        GgmlDType::F32,
                        1.0,
                    ));
                    specs.push((
                        b("attn_k_norm.weight"),
                        vec![L_HEAD_DIM],
                        GgmlDType::F32,
                        1.0,
                    ));
                    specs.push((
                        b("indexer.q_proj.weight"),
                        vec![L_INDEX_HEADS * L_INDEX_DIM, L_HIDDEN],
                        GgmlDType::F32,
                        0.0,
                    ));
                    specs.push((
                        b("indexer.k_proj.weight"),
                        vec![L_INDEX_DIM, L_HIDDEN],
                        GgmlDType::F32,
                        0.0,
                    ));
                    specs.push((
                        b("indexer.q_norm.weight"),
                        vec![L_INDEX_DIM],
                        GgmlDType::F32,
                        1.0,
                    ));
                    specs.push((
                        b("indexer.k_norm.weight"),
                        vec![L_INDEX_DIM],
                        GgmlDType::F32,
                        1.0,
                    ));
                } else {
                    let qkv = 2 * L_GDN_DIM + L_GDN_V_HEADS * L_GDN_DIM;
                    specs.push((
                        b("attn_qkv.weight"),
                        vec![qkv, L_HIDDEN],
                        GgmlDType::F32,
                        0.0,
                    ));
                    specs.push((
                        b("attn_gate.weight"),
                        vec![L_GDN_V_HEADS * L_GDN_DIM, L_HIDDEN],
                        GgmlDType::F32,
                        0.0,
                    ));
                    specs.push((
                        b("ssm_alpha.weight"),
                        vec![L_GDN_V_HEADS, L_HIDDEN],
                        GgmlDType::F32,
                        0.0,
                    ));
                    specs.push((
                        b("ssm_beta.weight"),
                        vec![L_GDN_V_HEADS, L_HIDDEN],
                        GgmlDType::F32,
                        0.0,
                    ));
                    specs.push((b("ssm_a"), vec![L_GDN_V_HEADS], GgmlDType::F32, -0.5));
                    specs.push((b("ssm_dt.bias"), vec![L_GDN_V_HEADS], GgmlDType::F32, 0.0));
                    specs.push((b("ssm_conv1d.weight"), vec![qkv, CONV], GgmlDType::F32, 0.0));
                    specs.push((b("ssm_norm.weight"), vec![L_GDN_DIM], GgmlDType::F32, 1.0));
                    specs.push((
                        b("ssm_out.weight"),
                        vec![L_HIDDEN, L_GDN_V_HEADS * L_GDN_DIM],
                        GgmlDType::F32,
                        0.0,
                    ));
                }
                specs.push((
                    b("ffn_gate_inp.weight"),
                    vec![L_EXPERTS, L_HIDDEN],
                    GgmlDType::F32,
                    0.0,
                ));
                specs.push((
                    b("ffn_gate_exps.weight"),
                    vec![L_EXPERTS, L_FFN, L_HIDDEN],
                    GgmlDType::Q8_0,
                    0.0,
                ));
                specs.push((
                    b("ffn_up_exps.weight"),
                    vec![L_EXPERTS, L_FFN, L_HIDDEN],
                    GgmlDType::Q8_0,
                    0.0,
                ));
                specs.push((
                    b("ffn_down_exps.weight"),
                    vec![L_EXPERTS, L_HIDDEN, L_FFN],
                    GgmlDType::Q8_0,
                    0.0,
                ));
                specs.push((
                    b("ffn_gate_shexp.weight"),
                    vec![L_FFN, L_HIDDEN],
                    GgmlDType::F32,
                    0.0,
                ));
                specs.push((
                    b("ffn_up_shexp.weight"),
                    vec![L_FFN, L_HIDDEN],
                    GgmlDType::F32,
                    0.0,
                ));
                specs.push((
                    b("ffn_down_shexp.weight"),
                    vec![L_HIDDEN, L_FFN],
                    GgmlDType::F32,
                    0.0,
                ));
                specs.push((
                    b("ffn_gate_inp_shexp.weight"),
                    vec![1, L_HIDDEN],
                    GgmlDType::F32,
                    0.0,
                ));
            }
            let quantized: Vec<(String, QTensor)> = specs
                .into_iter()
                .map(|(name, shape, dt, shift)| {
                    let count: usize = shape.iter().product();
                    let data: Vec<f32> = (0..count)
                        .map(|_| shift + rng.random_range(-0.12f32..0.12))
                        .collect();
                    let t = Tensor::from_vec(data, shape, &Device::Cpu)?;
                    Ok((name, QTensor::quantize(&t, dt)?))
                })
                .collect::<Result<_>>()?;
            let arch = gguf_file::Value::String(ARCH.into());
            let mut kv: Vec<(&str, &gguf_file::Value)> = vec![("general.architecture", &arch)];
            kv.extend(md.iter().map(|(k, v)| (k.as_str(), v)));
            let named: Vec<(&str, &QTensor)> =
                quantized.iter().map(|(n, t)| (n.as_str(), t)).collect();
            let mut file = Cursor::new(Vec::new());
            gguf_file::write(&mut file, &kv, &named)?;
            Ok(file.into_inner())
        };

        let bytes = build_long_zen6_gguf(0x2e07_2051)?;
        let load_model = || -> Result<(ModelWeights, Vec<(Tensor, Tensor)>)> {
            let mut file = Cursor::new(bytes.clone());
            let mut readers = [&mut file];
            let ct = Content::from_readers(&mut readers)?;
            let model = ModelWeights::from_gguf(
                ct,
                &dev,
                Box::new(DummyDeviceMapper {
                    nm_device: dev.clone(),
                }),
                AttentionImplementation::PagedAttention,
                DType::BF16,
            )?;
            {
                let mut cache = model.cache.hybrid();
                let slot = cache.allocate_seq().expect("recurrent slot") as u32;
                cache.set_state_indices(Some(Tensor::new(&[slot], &dev)?));
                cache.set_state_indices_host(Some(vec![slot]));
            }
            let x = 16 / DType::BF16.size_in_bytes();
            let n_attn = L_LAYERS / 4;
            let mut kv = Vec::with_capacity(n_attn * 2);
            for _ in 0..n_attn {
                kv.push((
                    Tensor::zeros(
                        (NUM_BLOCKS, L_KV_HEADS, L_HEAD_DIM / x, BLOCK_SIZE, x),
                        DType::BF16,
                        &dev,
                    )?,
                    Tensor::zeros(
                        (NUM_BLOCKS, L_KV_HEADS, L_HEAD_DIM, BLOCK_SIZE),
                        DType::BF16,
                        &dev,
                    )?,
                ));
            }
            for _ in 0..n_attn {
                kv.push((
                    Tensor::zeros(
                        (NUM_BLOCKS, 1, L_INDEX_DIM / x, BLOCK_SIZE, x),
                        DType::BF16,
                        &dev,
                    )?,
                    Tensor::zeros((NUM_BLOCKS, 1, L_INDEX_DIM, BLOCK_SIZE), DType::BF16, &dev)?,
                ));
            }
            Ok((model, kv))
        };

        let (eager_model, eager_kv) = load_model()?;
        let (graph_model, graph_kv) = load_model()?;
        let qsa_cfg = graph_model.qsa_config().expect("Zen7 QSA config");
        assert_eq!(qsa_cfg.ratio(), 4);
        assert_eq!(qsa_cfg.width(), 2051);
        let loc = dev.location();

        let make_meta = |offset: usize,
                         seq: usize,
                         tok_cpu: Option<u32>|
         -> Result<PagedAttentionInputMetadata> {
            let mut meta = PagedAttentionInputMetadata::dummy(&dev)?;
            meta.block_size = Some(BLOCK_SIZE);
            meta.is_first_prompt_chunk = offset == 0;
            let slots: Vec<i64> = (offset..offset + seq).map(|p| p as i64).collect();
            meta.slot_mappings = HashMap::from([(loc, Tensor::from_vec(slots, (1, seq), &dev)?)]);
            let ctx = offset + seq;
            let used_blocks = ctx.div_ceil(BLOCK_SIZE);
            let bucket_blocks = used_blocks.div_ceil(BUCKET_BLOCKS) * BUCKET_BLOCKS;
            let mut bt_u32 = vec![0u32; bucket_blocks];
            for b in 0..used_blocks {
                bt_u32[b] = b as u32;
            }
            let bt_usize: Vec<usize> = (0..used_blocks).collect();
            meta.block_tables = Some(HashMap::from([(
                loc,
                Tensor::from_vec(bt_u32, (1, bucket_blocks), &dev)?,
            )]));
            meta.block_tables_row0_cpu = Some(Arc::new(bt_usize));
            meta.block_table_signature = Some(vec![used_blocks as u64]);
            meta.context_lens = Some(HashMap::from([(
                loc,
                Tensor::from_vec(vec![ctx as u32], 1, &dev)?,
            )]));
            meta.max_context_len = Some(bucket_blocks * BLOCK_SIZE);
            meta.paged_context_lens_cpu = Some(vec![ctx]);
            meta.decode_tokens_cpu = tok_cpu.map(|t| vec![t]);
            Ok(meta)
        };

        // Prefill 2044 tokens in one dense prompt chunk (`offset = 0`, `2044 <= width(2051)`)
        // into both eager and graph models.
        let mut rng = StdRng::seed_from_u64(0x507a_2044);
        let prefill_toks: Vec<u32> = (0..2044)
            .map(|_| rng.random_range(1..L_VOCAB as u32))
            .collect();
        let prefill_ids = Tensor::from_vec(prefill_toks.clone(), (1, prefill_toks.len()), &dev)?;
        let prefill_meta = make_meta(0, prefill_toks.len(), None)?;
        let ep = eager_model.forward(
            &prefill_ids,
            &[vec![]],
            &[0],
            vec![(prefill_toks.len() - 1, 1)],
            Some((eager_kv.clone(), &prefill_meta)),
        )?;
        let gp = graph_model.forward(
            &prefill_ids,
            &[vec![]],
            &[0],
            vec![(prefill_toks.len() - 1, 1)],
            Some((graph_kv.clone(), &prefill_meta)),
        )?;
        dev.synchronize()?;
        let mut next_tok = ep.argmax(D::Minus1)?.flatten_all()?.to_vec1::<u32>()?[0];
        assert_eq!(
            next_tok,
            gp.argmax(D::Minus1)?.flatten_all()?.to_vec1::<u32>()?[0],
            "prefill 2044 argmax mismatch"
        );

        let mut history = prefill_toks;
        struct GraphEntry {
            key: CudaDecodeGraphKey,
            graph: crate::pipeline::cuda_graph::CudaGraphHandle,
            input_ids: Var,
            ngram_embed: Var,
            meta_buffers: CudaDecodeGraphMetadataBuffers,
            _meta: PagedAttentionInputMetadata,
            logits: Tensor,
        }
        let mut entries: Vec<GraphEntry> = Vec::new();
        let mut captures_boundary = 0usize;
        let mut replays_boundary = 0usize;
        let mut eager_fallbacks = 0usize;
        let mut max_diff_boundary = 0.0f32;
        let mut max_diff_dense_close = 0.0f32;
        let mut max_diff_sparse_close = 0.0f32;
        let mut max_diff_sparse_open = 0.0f32;
        let Device::Cuda(cuda_dev) = &dev else {
            unreachable!();
        };

        let mut run_graph_step = |pos: usize,
                                  tok: u32,
                                  prior: &[Vec<u32>],
                                  ids: &Tensor,
                                  meta: &PagedAttentionInputMetadata,
                                  captures: &mut usize,
                                  replays: &mut usize,
                                  fallbacks: &mut usize|
         -> Result<Tensor> {
            if !graph_model.can_use_decode_graph(&[pos]) {
                *fallbacks += 1;
                return graph_model.forward(
                    ids,
                    prior,
                    &[pos],
                    vec![(0, 1)],
                    Some((graph_kv.clone(), meta)),
                );
            }
            let key = CudaDecodeGraphKey::new(ids, meta, BLOCK_SIZE)?
                .with_recurrent_slot(graph_model.active_recurrent_slot())
                .with_recurrent_pool_gen(graph_model.recurrent_pool_generation())
                .with_qsa_mode(Some(qsa_cfg), &[pos], meta, BLOCK_SIZE);
            let embed = graph_model.compute_decode_ngram_embed_pinned_with_host(
                prior,
                ids,
                Some(&[tok]),
                None,
                &crate::memory::RequestMemoryScope::all(),
            )?;
            if let Some(idx) = entries.iter().position(|e| e.key == key) {
                let entry = &mut entries[idx];
                entry.input_ids.set(ids)?;
                entry.ngram_embed.set(&embed)?;
                entry.meta_buffers.copy_from(meta, &[pos])?;
                entry.graph.launch()?;
                graph_model.advance_hybrid_seqlen_offset(&[pos], 1);
                *replays += 1;
                Ok(entry.logits.clone())
            } else {
                let (meta_buffers, rebound_meta) = CudaDecodeGraphMetadataBuffers::new_with_qsa(
                    meta,
                    &[pos],
                    BLOCK_SIZE,
                    Some(qsa_cfg),
                )?;
                let _htod = cuda_dev.enable_cuda_graph_htod_cache();
                let warmup = graph_model.forward_decode_graph(
                    ids,
                    &embed,
                    &[pos],
                    vec![(0, 1)],
                    Some((graph_kv.clone(), &rebound_meta)),
                )?;
                dev.synchronize()?;
                let input_var = Var::from_tensor(ids)?;
                let embed_var = Var::from_tensor(&embed)?;
                let g_ids = input_var.as_detached_tensor();
                let g_embed = embed_var.as_detached_tensor();
                let (graph, logits) = capture_cuda_graph_with_output(&dev, &warmup, || {
                    graph_model.forward_decode_graph(
                        &g_ids,
                        &g_embed,
                        &[pos],
                        vec![(0, 1)],
                        Some((graph_kv.clone(), &rebound_meta)),
                    )
                })?;
                entries.push(GraphEntry {
                    key,
                    graph,
                    input_ids: input_var,
                    ngram_embed: embed_var,
                    meta_buffers,
                    _meta: rebound_meta,
                    logits,
                });
                *captures += 1;
                Ok(warmup)
            }
        };

        // Phase 1: Boundary parity across offset = 2044..2060 (crossing ratio=4 closes at
        // 2047, 2051, 2055, 2059 AND width=2051 dense->sparse transition at 2050->2051).
        for pos in 2044..2060usize {
            assert_eq!(history.len(), pos);
            let prior = vec![history[pos - 2..pos].to_vec()];
            let ids = Tensor::from_vec(vec![next_tok], (1, 1), &dev)?;
            let meta = make_meta(pos, 1, Some(next_tok))?;

            let eager_logits = eager_model.forward(
                &ids,
                &prior,
                &[pos],
                vec![(0, 1)],
                Some((eager_kv.clone(), &meta)),
            )?;
            dev.synchronize()?;
            let graph_logits = run_graph_step(
                pos,
                next_tok,
                &prior,
                &ids,
                &meta,
                &mut captures_boundary,
                &mut replays_boundary,
                &mut eager_fallbacks,
            )?;
            dev.synchronize()?;

            let ev = eager_logits
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let gv = graph_logits
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let md = ev
                .iter()
                .zip(&gv)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            max_diff_boundary = max_diff_boundary.max(md);
            if pos + 1 <= 2051 && (pos + 1) % 4 == 0 {
                max_diff_dense_close = max_diff_dense_close.max(md);
            } else if pos + 1 > 2051 && (pos + 1) % 4 == 0 {
                max_diff_sparse_close = max_diff_sparse_close.max(md);
            } else if pos + 1 > 2051 {
                max_diff_sparse_open = max_diff_sparse_open.max(md);
            }
            let e_tok = eager_logits
                .argmax(D::Minus1)?
                .flatten_all()?
                .to_vec1::<u32>()?[0];
            let g_tok = graph_logits
                .argmax(D::Minus1)?
                .flatten_all()?
                .to_vec1::<u32>()?[0];
            assert_eq!(
                g_tok, e_tok,
                "Long-context Zen7 CUDA graph token mismatch at pos={pos}: graph={g_tok} eager={e_tok} max_diff={md}"
            );
            assert!(
                md < 2e-2,
                "Long-context Zen7 CUDA graph logit divergence at pos={pos}: max_diff={md}"
            );
            history.push(next_tok);
            next_tok = e_tok;
        }
        assert_eq!(
            eager_fallbacks, 0,
            "expected 0 eager bailouts across offset 2044..2060"
        );
        // 2044(cap), 2045-2046(rep), 2047(cap dense-close), 2048(cap new block bucket),
        // 2049-2050(rep), 2051-2054(4 sparse phase caps), 2055-2059(5 pure sparse replays!).
        assert!(
            replays_boundary >= 9,
            "expected >=9 replays across 2044..2060 (incl. 5 sparse replays on 2055..2060), got {replays_boundary}"
        );

        // Phase 2: Steady-state sparse latency + parity benchmark across offset = 2060..2124
        // (64 consecutive sparse decode steps = 16 full 4-phase cycles, ZERO re-capture!).
        const BENCH_STEPS: usize = 64;
        let bench_toks: Vec<u32> = (0..BENCH_STEPS)
            .map(|i| ((next_tok as usize + i * 7) % (L_VOCAB - 1) + 1) as u32)
            .collect();
        let mut bench_priors = Vec::with_capacity(BENCH_STEPS);
        let mut bench_ids = Vec::with_capacity(BENCH_STEPS);
        let mut bench_metas = Vec::with_capacity(BENCH_STEPS);
        let mut h_plan = history.clone();
        for (i, &tok) in bench_toks.iter().enumerate() {
            let pos = 2060 + i;
            bench_priors.push(vec![h_plan[pos - 2..pos].to_vec()]);
            bench_ids.push(Tensor::from_vec(vec![tok], (1, 1), &dev)?);
            bench_metas.push(make_meta(pos, 1, Some(tok))?);
            h_plan.push(tok);
        }

        // Timed steady-state CUDA graph replay loop (64 sparse steps, zero captures).
        let mut captures_bench = 0usize;
        let mut replays_bench = 0usize;
        let mut graph_bench_out = Vec::with_capacity(BENCH_STEPS);
        dev.synchronize()?;
        let t_graph = std::time::Instant::now();
        for i in 0..BENCH_STEPS {
            let pos = 2060 + i;
            let out = run_graph_step(
                pos,
                bench_toks[i],
                &bench_priors[i],
                &bench_ids[i],
                &bench_metas[i],
                &mut captures_bench,
                &mut replays_bench,
                &mut eager_fallbacks,
            )?;
            graph_bench_out.push(out.copy()?);
        }
        dev.synchronize()?;
        let graph_us_per_step = t_graph.elapsed().as_secs_f64() * 1e6 / BENCH_STEPS as f64;

        // Timed steady-state eager decode loop (same 64 sparse steps).
        let mut eager_bench_out = Vec::with_capacity(BENCH_STEPS);
        dev.synchronize()?;
        let t_eager = std::time::Instant::now();
        for i in 0..BENCH_STEPS {
            let pos = 2060 + i;
            let out = eager_model.forward(
                &bench_ids[i],
                &bench_priors[i],
                &[pos],
                vec![(0, 1)],
                Some((eager_kv.clone(), &bench_metas[i])),
            )?;
            eager_bench_out.push(out);
        }
        dev.synchronize()?;
        let eager_us_per_step = t_eager.elapsed().as_secs_f64() * 1e6 / BENCH_STEPS as f64;

        for (idx, ((ek, ev), (gk, gv))) in eager_kv.iter().zip(&graph_kv).enumerate() {
            let kd = (&ek.to_dtype(DType::F32)? - &gk.to_dtype(DType::F32)?)?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?;
            let vd = (&ev.to_dtype(DType::F32)? - &gv.to_dtype(DType::F32)?)?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?;
            assert!(
                kd < 1e-3 && vd < 1e-3,
                "Paged KV/index cache divergence at kv[{idx}]: k_max_diff={kd} v_max_diff={vd}"
            );
        }

        assert_eq!(
            eager_fallbacks, 0,
            "expected 0 eager bailouts across all 80 decode steps (2044..2124)"
        );
        assert_eq!(
            captures_bench, 0,
            "expected 0 re-captures across 64 steady-state sparse steps (2060..2124), got {captures_bench}"
        );
        assert_eq!(replays_bench, BENCH_STEPS);

        let mut max_diff_bench = 0.0f32;
        for i in 0..BENCH_STEPS {
            let pos = 2060 + i;
            let ev = eager_bench_out[i]
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let gv = graph_bench_out[i]
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let md = ev
                .iter()
                .zip(&gv)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            max_diff_bench = max_diff_bench.max(md);
            let e_tok = eager_bench_out[i]
                .argmax(D::Minus1)?
                .flatten_all()?
                .to_vec1::<u32>()?[0];
            let g_tok = graph_bench_out[i]
                .argmax(D::Minus1)?
                .flatten_all()?
                .to_vec1::<u32>()?[0];
            assert_eq!(
                g_tok, e_tok,
                "Bench sparse token mismatch at pos={pos}: graph={g_tok} eager={e_tok} max_diff={md}"
            );
            assert!(
                md < 1e-3,
                "Bench sparse logit divergence at pos={pos}: max_diff={md}"
            );
        }
        let speedup = eager_us_per_step / graph_us_per_step;
        eprintln!(
            "[Zen7 GB10 CUDA Decode Graph 2044..2124] bailouts=0/80 (100% graph) | boundary(2044..2060): caps={captures_boundary} replays={replays_boundary} max_diff={max_diff_boundary:.6} (dense_close={max_diff_dense_close:.6} sparse_close={max_diff_sparse_close:.6} sparse_open={max_diff_sparse_open:.6}) | bench(2060..2124, 64 sparse steps): caps={captures_bench} replays={replays_bench} max_diff={max_diff_bench:.6} | eager={eager_us_per_step:.1} us/step vs graph={graph_us_per_step:.1} us/step ({speedup:.2}x)"
        );
        Ok(())
    }

    /// End-to-end batched (`B=4`) CUDA decode graph parity + slot-permutation + latency test on a
    /// real Zen 7 GDN (K=V=128) + QSA (ratio=4) + PLE n-gram + MoE model:
    /// - Prefills 4 sequences with staggered prompt lengths (`5, 6, 7, 8`) so every single decode
    ///   step has a DIFFERENT subset of sequences closing QSA groups.
    /// - Verifies ONE single captured CUDA decode graph covers all 12 decode steps (zero bailouts,
    ///   zero re-captures even after permuting active slot order `[0,1,2,3] -> [2,0,3,1]` mid-run!).
    /// - Verifies exact token + logit parity against the eager model across all 4 sequences & steps.
    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_batched_decode_graph_parity_and_slot_permutation() -> Result<()> {
        use crate::pipeline::cuda_graph::{
            capture_cuda_graph_with_output, CudaDecodeGraphKey, CudaDecodeGraphMetadataBuffers,
        };
        use crate::pipeline::text_models_inputs_processor::PagedAttentionInputMetadata;
        use hanzo_ml::{Var, D};
        use std::collections::HashMap;

        let Ok(dev) = Device::new_cuda_with_stream(0) else {
            return Ok(());
        };
        if let Device::Cuda(cuda) = &dev {
            unsafe { cuda.disable_event_tracking() };
        }

        const BATCH: usize = 4;
        const B_VOCAB: usize = 32;
        const B_HIDDEN: usize = 64;
        const B_STREAMS: usize = 2;
        const B_RANK: usize = 8;
        const B_HEADS: usize = 8;
        const B_KV_HEADS: usize = 2;
        const B_HEAD_DIM: usize = 128;
        const B_GDN_V_HEADS: usize = 2;
        const B_GDN_DIM: usize = 128; // K = V = 128 exercises in-place indexed CUDA GDN mixer!
        const B_EXPERTS: usize = 4;
        const B_FFN: usize = 64;
        const B_INDEX_HEADS: usize = 4;
        const B_INDEX_DIM: usize = 128;
        const B_TOP_K: usize = 2048;
        const B_RATIO: usize = 4;
        const B_LAYERS: usize = 4;
        const BLOCK_SIZE: usize = 16;
        const BLOCKS_PER_SEQ: usize = 4;
        const NUM_BLOCKS: usize = BATCH * BLOCKS_PER_SEQ + 4;
        const CONTEXT_LEN: usize = 4096;

        let build_zen7_batched_gguf = |seed: u64| -> Result<Vec<u8>> {
            use gguf_file::Value::{Array, F32, I32, U32, U64};
            let i32s = |v: &[i32]| Array(v.iter().map(|&x| I32(x)).collect());
            let u64s = |v: &[u64]| Array(v.iter().map(|&x| U64(x)).collect());
            let n = |x: usize| U32(x as u32);
            let ratios: Vec<i32> = (0..B_LAYERS)
                .map(|i| if i % 4 == 3 { B_RATIO as i32 } else { 0 })
                .collect();
            let md: HashMap<String, gguf_file::Value> = [
                ("attention.head_count", n(B_HEADS)),
                ("attention.head_count_kv", n(B_KV_HEADS)),
                ("attention.key_length", n(B_HEAD_DIM)),
                ("attention.value_length", n(B_HEAD_DIM)),
                ("attention.layer_norm_rms_epsilon", F32(1e-6)),
                ("attention.indexer.head_count", n(B_INDEX_HEADS)),
                ("attention.indexer.key_length", n(B_INDEX_DIM)),
                ("attention.indexer.top_k", n(B_TOP_K)),
                ("attention.compress_ratios", i32s(&ratios)),
                ("block_count", n(B_LAYERS)),
                ("context_length", n(CONTEXT_LEN)),
                ("embedding_length", n(B_HIDDEN)),
                ("expert_count", n(B_EXPERTS)),
                ("expert_feed_forward_length", n(B_FFN)),
                ("expert_shared_feed_forward_length", n(B_FFN)),
                ("expert_used_count", n(2)),
                ("full_attention_interval", n(4)),
                ("hyper_connection.count", n(B_STREAMS)),
                ("ple.layers", i32s(&[1])),
                ("ple.ngram_size", n(MULT.len())),
                ("ple.heads_per_ngram", n(2)),
                ("ple.eos_token_id", U32(EOS)),
                ("ple.layer_multipliers", u64s(&MULT)),
                ("ple.head_offsets", u64s(&OFFSET)),
                ("ple.head_vocab_sizes", u64s(&SIZE)),
                ("rope.dimension_count", n(32)),
                ("rope.dimension_sections", i32s(&[8, 4, 4, 0])),
                ("rope.freq_base", F32(10_000.0)),
                ("ssm.conv_kernel", n(CONV)),
                ("ssm.group_count", n(1)),
                ("ssm.inner_size", n(B_GDN_V_HEADS * B_GDN_DIM)),
                ("ssm.state_size", n(B_GDN_DIM)),
                ("ssm.time_step_rank", n(B_GDN_V_HEADS)),
            ]
            .into_iter()
            .map(|(k, v)| (format!("{ARCH}.{k}"), v))
            .collect();

            let mut rng = StdRng::seed_from_u64(seed);
            let width = B_STREAMS * B_HIDDEN;
            let embed_w = SIZE.len() * ROW;
            let table_rows = (OFFSET[3] + SIZE[3]) as usize;
            let mut specs: Vec<(String, Vec<usize>, GgmlDType, f32)> = vec![
                (
                    "token_embd.weight".into(),
                    vec![B_VOCAB, B_HIDDEN],
                    GgmlDType::F32,
                    0.0,
                ),
                (
                    "output.weight".into(),
                    vec![B_VOCAB, B_HIDDEN],
                    GgmlDType::F32,
                    0.0,
                ),
                (
                    "output_hc_norm.weight".into(),
                    vec![width],
                    GgmlDType::F32,
                    1.0,
                ),
                (
                    "output_hc_down.weight".into(),
                    vec![B_RANK, width],
                    GgmlDType::F32,
                    0.0,
                ),
                (
                    "output_hc_up.weight".into(),
                    vec![width, B_RANK],
                    GgmlDType::F32,
                    0.0,
                ),
                (
                    "per_layer_token_embd.weight".into(),
                    vec![table_rows, ROW],
                    GgmlDType::F32,
                    0.0,
                ),
            ];
            for i in 0..B_LAYERS {
                let b = |name: &str| format!("blk.{i}.{name}");
                for p in ["hc_attn", "hc_ffn"] {
                    specs.push((
                        b(&format!("{p}_norm.weight")),
                        vec![width],
                        GgmlDType::F32,
                        1.0,
                    ));
                    specs.push((
                        b(&format!("{p}_down.weight")),
                        vec![B_RANK, width],
                        GgmlDType::F32,
                        0.0,
                    ));
                    specs.push((
                        b(&format!("{p}_up.weight")),
                        vec![width, B_RANK],
                        GgmlDType::F32,
                        0.0,
                    ));
                    specs.push((
                        b(&format!("{p}_inject.weight")),
                        vec![B_STREAMS, width],
                        GgmlDType::F32,
                        0.0,
                    ));
                }
                if i == 1 {
                    specs.push((
                        b("ple_key.weight"),
                        vec![width, embed_w],
                        GgmlDType::F32,
                        0.0,
                    ));
                    specs.push((
                        b("ple_value.weight"),
                        vec![B_HIDDEN, embed_w],
                        GgmlDType::F32,
                        0.0,
                    ));
                    specs.push((b("ple_norm_query.weight"), vec![width], GgmlDType::F32, 1.0));
                    specs.push((b("ple_norm_key.weight"), vec![width], GgmlDType::F32, 1.0));
                    specs.push((b("ple_norm_conv.weight"), vec![width], GgmlDType::F32, 1.0));
                    specs.push((
                        b("ple_conv1d.weight"),
                        vec![width, CONV],
                        GgmlDType::F32,
                        0.0,
                    ));
                }
                if i % 4 == 3 {
                    specs.push((
                        b("attn_q.weight"),
                        vec![2 * B_HEADS * B_HEAD_DIM, B_HIDDEN],
                        GgmlDType::F32,
                        0.0,
                    ));
                    specs.push((
                        b("attn_k.weight"),
                        vec![B_KV_HEADS * B_HEAD_DIM, B_HIDDEN],
                        GgmlDType::F32,
                        0.0,
                    ));
                    specs.push((
                        b("attn_v.weight"),
                        vec![B_KV_HEADS * B_HEAD_DIM, B_HIDDEN],
                        GgmlDType::F32,
                        0.0,
                    ));
                    specs.push((
                        b("attn_output.weight"),
                        vec![B_HIDDEN, B_HEADS * B_HEAD_DIM],
                        GgmlDType::F32,
                        0.0,
                    ));
                    specs.push((
                        b("attn_q_norm.weight"),
                        vec![B_HEAD_DIM],
                        GgmlDType::F32,
                        1.0,
                    ));
                    specs.push((
                        b("attn_k_norm.weight"),
                        vec![B_HEAD_DIM],
                        GgmlDType::F32,
                        1.0,
                    ));
                    specs.push((
                        b("indexer.q_proj.weight"),
                        vec![B_INDEX_HEADS * B_INDEX_DIM, B_HIDDEN],
                        GgmlDType::F32,
                        0.0,
                    ));
                    specs.push((
                        b("indexer.k_proj.weight"),
                        vec![B_INDEX_DIM, B_HIDDEN],
                        GgmlDType::F32,
                        0.0,
                    ));
                    specs.push((
                        b("indexer.q_norm.weight"),
                        vec![B_INDEX_DIM],
                        GgmlDType::F32,
                        1.0,
                    ));
                    specs.push((
                        b("indexer.k_norm.weight"),
                        vec![B_INDEX_DIM],
                        GgmlDType::F32,
                        1.0,
                    ));
                } else {
                    let qkv = 2 * B_GDN_DIM + B_GDN_V_HEADS * B_GDN_DIM;
                    specs.push((
                        b("attn_qkv.weight"),
                        vec![qkv, B_HIDDEN],
                        GgmlDType::F32,
                        0.0,
                    ));
                    specs.push((
                        b("attn_gate.weight"),
                        vec![B_GDN_V_HEADS * B_GDN_DIM, B_HIDDEN],
                        GgmlDType::F32,
                        0.0,
                    ));
                    specs.push((
                        b("ssm_beta.weight"),
                        vec![B_GDN_V_HEADS, B_HIDDEN],
                        GgmlDType::F32,
                        0.0,
                    ));
                    specs.push((
                        b("ssm_alpha.weight"),
                        vec![B_GDN_V_HEADS, B_HIDDEN],
                        GgmlDType::F32,
                        0.0,
                    ));
                    specs.push((b("ssm_conv1d.weight"), vec![CONV, qkv], GgmlDType::F32, 0.0));
                    specs.push((b("ssm_dt.bias"), vec![B_GDN_V_HEADS], GgmlDType::F32, 0.0));
                    specs.push((b("ssm_a"), vec![B_GDN_V_HEADS], GgmlDType::F32, -0.5));
                    specs.push((b("ssm_norm.weight"), vec![B_GDN_DIM], GgmlDType::F32, 1.0));
                    specs.push((
                        b("ssm_out.weight"),
                        vec![B_HIDDEN, B_GDN_V_HEADS * B_GDN_DIM],
                        GgmlDType::F32,
                        0.0,
                    ));
                }
                specs.push((
                    b("ffn_gate_inp.weight"),
                    vec![B_EXPERTS, B_HIDDEN],
                    GgmlDType::F32,
                    0.0,
                ));
                specs.push((
                    b("ffn_gate_exps.weight"),
                    vec![B_EXPERTS, B_FFN, B_HIDDEN],
                    GgmlDType::Q8_0,
                    0.0,
                ));
                specs.push((
                    b("ffn_up_exps.weight"),
                    vec![B_EXPERTS, B_FFN, B_HIDDEN],
                    GgmlDType::Q8_0,
                    0.0,
                ));
                specs.push((
                    b("ffn_down_exps.weight"),
                    vec![B_EXPERTS, B_HIDDEN, B_FFN],
                    GgmlDType::Q8_0,
                    0.0,
                ));
                specs.push((
                    b("ffn_gate_shexp.weight"),
                    vec![B_FFN, B_HIDDEN],
                    GgmlDType::F32,
                    0.0,
                ));
                specs.push((
                    b("ffn_up_shexp.weight"),
                    vec![B_FFN, B_HIDDEN],
                    GgmlDType::F32,
                    0.0,
                ));
                specs.push((
                    b("ffn_down_shexp.weight"),
                    vec![B_HIDDEN, B_FFN],
                    GgmlDType::F32,
                    0.0,
                ));
                specs.push((
                    b("ffn_gate_inp_shexp.weight"),
                    vec![1, B_HIDDEN],
                    GgmlDType::F32,
                    0.0,
                ));
            }
            let quantized: Vec<(String, QTensor)> = specs
                .into_iter()
                .map(|(name, shape, dt, shift)| {
                    let count: usize = shape.iter().product();
                    let data: Vec<f32> = (0..count)
                        .map(|_| shift + rng.random_range(-0.12f32..0.12))
                        .collect();
                    let t = Tensor::from_vec(data, shape, &Device::Cpu)?;
                    Ok((name, QTensor::quantize(&t, dt)?))
                })
                .collect::<Result<_>>()?;
            let arch = gguf_file::Value::String(ARCH.into());
            let mut kv: Vec<(&str, &gguf_file::Value)> = vec![("general.architecture", &arch)];
            kv.extend(md.iter().map(|(k, v)| (k.as_str(), v)));
            let named: Vec<(&str, &QTensor)> =
                quantized.iter().map(|(n, t)| (n.as_str(), t)).collect();
            let mut file = Cursor::new(Vec::new());
            gguf_file::write(&mut file, &kv, &named)?;
            Ok(file.into_inner())
        };

        let bytes = build_zen7_batched_gguf(0xba7c_b004)?;
        let load_model = || -> Result<(ModelWeights, Vec<(Tensor, Tensor)>, Vec<u32>)> {
            let mut file = Cursor::new(bytes.clone());
            let mut readers = [&mut file];
            let ct = Content::from_readers(&mut readers)?;
            let model = ModelWeights::from_gguf(
                ct,
                &dev,
                Box::new(DummyDeviceMapper {
                    nm_device: dev.clone(),
                }),
                AttentionImplementation::PagedAttention,
                DType::BF16,
            )?;
            let mut slots = Vec::with_capacity(BATCH);
            {
                let mut cache = model.cache.hybrid();
                for _ in 0..BATCH {
                    slots.push(cache.allocate_seq().expect("recurrent slot") as u32);
                }
            }
            let x = 16 / DType::BF16.size_in_bytes();
            let kv = vec![
                (
                    Tensor::zeros(
                        (NUM_BLOCKS, B_KV_HEADS, B_HEAD_DIM / x, BLOCK_SIZE, x),
                        DType::BF16,
                        &dev,
                    )?,
                    Tensor::zeros(
                        (NUM_BLOCKS, B_KV_HEADS, B_HEAD_DIM, BLOCK_SIZE),
                        DType::BF16,
                        &dev,
                    )?,
                ),
                (
                    Tensor::zeros(
                        (NUM_BLOCKS, 1, B_INDEX_DIM / x, BLOCK_SIZE, x),
                        DType::BF16,
                        &dev,
                    )?,
                    Tensor::zeros((NUM_BLOCKS, 1, B_INDEX_DIM, BLOCK_SIZE), DType::BF16, &dev)?,
                ),
            ];
            Ok((model, kv, slots))
        };

        let (eager_model, eager_kv, slots_base) = load_model()?;
        let (graph_model, graph_kv, slots_graph) = load_model()?;
        assert_eq!(slots_base, slots_graph);
        let qsa_cfg = graph_model.qsa_config().expect("QSA config");
        let loc = dev.location();

        // Staggered prompt lengths [5, 6, 7, 8] -> every decode step has a distinct subset closing QSA groups!
        let mut rng = StdRng::seed_from_u64(0x57a9_0004);
        let prompt_lens = [5usize, 6, 7, 8];
        let mut histories: Vec<Vec<u32>> = prompt_lens
            .iter()
            .map(|&len| {
                (0..len)
                    .map(|_| rng.random_range(1..B_VOCAB as u32))
                    .collect()
            })
            .collect();
        // Each sequence `s` owns disjoint physical KV blocks `[s*BLOCKS_PER_SEQ .. (s+1)*BLOCKS_PER_SEQ]`.
        let seq_blocks = |s: usize| -> Vec<u32> {
            (0..BLOCKS_PER_SEQ)
                .map(|j| (s * BLOCKS_PER_SEQ + j) as u32)
                .collect()
        };

        // Prefill each sequence independently (B=1) so every sequence has an exact KV + GDN + PLE state.
        let mut next_toks = vec![0u32; BATCH];
        for s in 0..BATCH {
            let p_toks = &histories[s];
            let blks = seq_blocks(s);
            let slot_vals: Vec<i64> = (0..p_toks.len())
                .map(|p| (blks[p / BLOCK_SIZE] as usize * BLOCK_SIZE + p % BLOCK_SIZE) as i64)
                .collect();
            let mut meta = PagedAttentionInputMetadata::dummy(&dev)?;
            meta.block_size = Some(BLOCK_SIZE);
            meta.is_first_prompt_chunk = true;
            meta.slot_mappings =
                HashMap::from([(loc, Tensor::from_vec(slot_vals, (1, p_toks.len()), &dev)?)]);
            meta.block_tables = Some(HashMap::from([(
                loc,
                Tensor::from_vec(blks.clone(), (1, BLOCKS_PER_SEQ), &dev)?,
            )]));
            meta.block_tables_cpu = Some(Arc::new(vec![blks.clone()]));
            meta.full_block_tables_cpu = meta.block_tables_cpu.clone();
            meta.slot_real_lens_cpu = Some(vec![p_toks.len()]);
            meta.context_lens = Some(HashMap::from([(
                loc,
                Tensor::from_vec(vec![p_toks.len() as u32], 1, &dev)?,
            )]));
            meta.max_context_len = Some(BLOCKS_PER_SEQ * BLOCK_SIZE);
            meta.paged_context_lens_cpu = Some(vec![p_toks.len()]);
            let ids = Tensor::from_vec(p_toks.clone(), (1, p_toks.len()), &dev)?;
            for (m, kv) in [(&eager_model, &eager_kv), (&graph_model, &graph_kv)] {
                let mut hc = m.cache.hybrid();
                hc.set_state_indices(Some(Tensor::new(&[slots_base[s]], &dev)?));
                hc.set_state_indices_host(Some(vec![slots_base[s]]));
                drop(hc);
                let out = m.forward(
                    &ids,
                    &[vec![]],
                    &[0],
                    vec![(p_toks.len() - 1, 1)],
                    Some((kv.clone(), &meta)),
                )?;
                if std::ptr::eq(m, &eager_model) {
                    next_toks[s] = out.argmax(D::Minus1)?.flatten_all()?.to_vec1::<u32>()?[0];
                }
            }
        }
        dev.synchronize()?;

        let mut offsets: Vec<usize> = prompt_lens.to_vec();
        struct BatchedGraphEntry {
            key: CudaDecodeGraphKey,
            graph: crate::pipeline::cuda_graph::CudaGraphHandle,
            input_ids: Var,
            ngram_embed: Var,
            meta_buffers: CudaDecodeGraphMetadataBuffers,
            _meta: PagedAttentionInputMetadata,
            logits: Tensor,
        }
        let mut entries: Vec<BatchedGraphEntry> = Vec::new();
        let mut captures = 0usize;
        let mut replays = 0usize;
        let mut max_logit_diff = 0.0f32;
        let Device::Cuda(cuda_dev) = &dev else {
            unreachable!();
        };

        // Run 12 batched decode steps; after step 6 permute batch row order `[2, 0, 3, 1]`
        // to prove ONE captured graph replays identically across arbitrary slot permutations!
        for step_idx in 0..12usize {
            let order: [usize; BATCH] = if step_idx < 6 {
                [0, 1, 2, 3]
            } else {
                [2, 0, 3, 1]
            };
            let active_slots: Vec<u32> = order.iter().map(|&s| slots_base[s]).collect();
            let active_offsets: Vec<usize> = order.iter().map(|&s| offsets[s]).collect();
            let active_toks: Vec<u32> = order.iter().map(|&s| next_toks[s]).collect();
            let active_priors: Vec<Vec<u32>> = order
                .iter()
                .map(|&s| {
                    let h = &histories[s];
                    h[h.len().saturating_sub(MULT.len() - 1)..].to_vec()
                })
                .collect();

            let mut slot_map_vals = Vec::with_capacity(BATCH);
            let mut bt_flat = Vec::with_capacity(BATCH * BLOCKS_PER_SEQ);
            let mut bt_cpu = Vec::with_capacity(BATCH);
            let mut ctx_lens_u32 = Vec::with_capacity(BATCH);
            let mut ctx_lens_usize = Vec::with_capacity(BATCH);
            for (&s, &pos) in order.iter().zip(&active_offsets) {
                let blks = seq_blocks(s);
                let phys_slot = blks[pos / BLOCK_SIZE] as usize * BLOCK_SIZE + pos % BLOCK_SIZE;
                slot_map_vals.push(phys_slot as i64);
                bt_flat.extend_from_slice(&blks);
                bt_cpu.push(blks);
                ctx_lens_u32.push((pos + 1) as u32);
                ctx_lens_usize.push(pos + 1);
            }
            let mut meta = PagedAttentionInputMetadata::dummy(&dev)?;
            meta.block_size = Some(BLOCK_SIZE);
            meta.is_first_prompt_chunk = false;
            meta.slot_mappings =
                HashMap::from([(loc, Tensor::from_vec(slot_map_vals, (BATCH, 1), &dev)?)]);
            meta.block_tables = Some(HashMap::from([(
                loc,
                Tensor::from_vec(bt_flat, (BATCH, BLOCKS_PER_SEQ), &dev)?,
            )]));
            meta.block_tables_cpu = Some(Arc::new(bt_cpu));
            meta.full_block_tables_cpu = meta.block_tables_cpu.clone();
            meta.slot_real_lens_cpu = Some(vec![1; BATCH]);
            meta.block_table_signature = Some(vec![step_idx as u64 + 1]);
            meta.context_lens = Some(HashMap::from([(
                loc,
                Tensor::from_vec(ctx_lens_u32, (BATCH,), &dev)?,
            )]));
            meta.max_context_len = Some(BLOCKS_PER_SEQ * BLOCK_SIZE);
            meta.paged_context_lens_cpu = Some(ctx_lens_usize);
            meta.decode_tokens_cpu = Some(active_toks.clone());

            let ids = Tensor::from_vec(active_toks.clone(), (BATCH, 1), &dev)?;
            let slots_t = Tensor::from_vec(active_slots.clone(), (BATCH,), &dev)?;

            // Set live batch slots on both models.
            for m in [&eager_model, &graph_model] {
                let mut hc = m.cache.hybrid();
                hc.set_state_indices(Some(slots_t.clone()));
                hc.set_state_indices_host(Some(active_slots.clone()));
            }
            assert!(
                graph_model.can_use_decode_graph(&active_offsets),
                "step {step_idx}: batched dense decode must be graph-eligible"
            );
            assert_eq!(graph_model.active_recurrent_slot(), None);
            let active_rec_idx = graph_model
                .active_recurrent_state_indices()
                .expect("B>1 active_recurrent_state_indices");

            // Eager reference step.
            let eager_logits = eager_model.forward(
                &ids,
                &active_priors,
                &active_offsets,
                vec![(0, 1); BATCH],
                Some((eager_kv.clone(), &meta)),
            )?;

            // Batched CUDA decode graph step.
            let key = CudaDecodeGraphKey::new(&ids, &meta, BLOCK_SIZE)?
                .with_recurrent_slot(graph_model.active_recurrent_slot())
                .with_recurrent_pool_gen(graph_model.recurrent_pool_generation())
                .with_qsa_mode(Some(qsa_cfg), &active_offsets, &meta, BLOCK_SIZE);
            let embed = graph_model.compute_decode_ngram_embed_pinned_with_host(
                &active_priors,
                &ids,
                meta.decode_tokens_cpu.as_deref(),
                None,
                &crate::memory::RequestMemoryScope::all(),
            )?;
            let graph_logits = if let Some(idx) = entries.iter().position(|e| e.key == key) {
                let entry = &mut entries[idx];
                entry.input_ids.set(&ids)?;
                entry.ngram_embed.set(&embed)?;
                entry.meta_buffers.copy_from_with_recurrent(
                    &meta,
                    &active_offsets,
                    Some(&active_rec_idx),
                )?;
                entry.graph.launch()?;
                graph_model.advance_hybrid_seqlen_offset(&active_offsets, 1);
                replays += 1;
                entry.logits.clone()
            } else {
                let (meta_buffers, rebound_meta) =
                    CudaDecodeGraphMetadataBuffers::new_with_qsa_and_recurrent(
                        &meta,
                        &active_offsets,
                        BLOCK_SIZE,
                        Some(qsa_cfg),
                        Some(&active_rec_idx),
                    )?;
                let _htod = cuda_dev.enable_cuda_graph_htod_cache();
                let warmup = graph_model.forward_decode_graph(
                    &ids,
                    &embed,
                    &active_offsets,
                    vec![(0, 1); BATCH],
                    Some((graph_kv.clone(), &rebound_meta)),
                )?;
                dev.synchronize()?;
                let input_var = Var::from_tensor(&ids)?;
                let embed_var = Var::from_tensor(&embed)?;
                let g_ids = input_var.as_detached_tensor();
                let g_embed = embed_var.as_detached_tensor();
                let (graph, logits) = capture_cuda_graph_with_output(&dev, &warmup, || {
                    graph_model.forward_decode_graph(
                        &g_ids,
                        &g_embed,
                        &active_offsets,
                        vec![(0, 1); BATCH],
                        Some((graph_kv.clone(), &rebound_meta)),
                    )
                })?;
                entries.push(BatchedGraphEntry {
                    key,
                    graph,
                    input_ids: input_var,
                    ngram_embed: embed_var,
                    meta_buffers,
                    _meta: rebound_meta,
                    logits,
                });
                captures += 1;
                warmup
            };
            dev.synchronize()?;

            let ev = eager_logits
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let gv = graph_logits
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let md = ev
                .iter()
                .zip(&gv)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            max_logit_diff = max_logit_diff.max(md);
            let e_arg = eager_logits
                .argmax(D::Minus1)?
                .flatten_all()?
                .to_vec1::<u32>()?;
            let g_arg = graph_logits
                .argmax(D::Minus1)?
                .flatten_all()?
                .to_vec1::<u32>()?;
            assert_eq!(
                g_arg, e_arg,
                "Batched Zen7 CUDA graph token mismatch at step={step_idx} order={order:?} max_diff={md}"
            );
            assert!(
                md < 2e-2,
                "Batched Zen7 CUDA graph logit divergence at step={step_idx}: max_diff={md}"
            );

            for (row, &s) in order.iter().enumerate() {
                histories[s].push(next_toks[s]);
                offsets[s] += 1;
                next_toks[s] = e_arg[row];
            }
        }
        assert_eq!(
            captures, 1,
            "expected ONE captured batched graph across all 12 steps (including mixed QSA closings and slot permutation), got {captures}"
        );
        assert_eq!(replays, 11);

        // Steady-state B=4 batched CUDA decode graph vs eager latency (32 steps, zero re-captures).
        const BENCH_STEPS: usize = 32;
        let bench_order = [2usize, 0, 3, 1];
        let mut bench_priors = Vec::with_capacity(BENCH_STEPS);
        let mut bench_ids = Vec::with_capacity(BENCH_STEPS);
        let mut bench_metas = Vec::with_capacity(BENCH_STEPS);
        let mut bench_offsets = Vec::with_capacity(BENCH_STEPS);
        let mut plan_histories = histories.clone();
        let mut plan_offsets = offsets.clone();
        let mut plan_toks = next_toks.clone();
        let bench_rec_slots: Vec<u32> = bench_order.iter().map(|&s| slots_base[s]).collect();
        let bench_rec_idx = Tensor::new(bench_rec_slots.as_slice(), &dev)?;
        for step_idx in 0..BENCH_STEPS {
            let active_offsets: Vec<usize> = bench_order.iter().map(|&s| plan_offsets[s]).collect();
            let active_toks: Vec<u32> = bench_order.iter().map(|&s| plan_toks[s]).collect();
            let active_priors: Vec<Vec<u32>> = bench_order
                .iter()
                .map(|&s| {
                    let h = &plan_histories[s];
                    h[h.len() - 2..].to_vec()
                })
                .collect();
            let mut slot_vals = Vec::with_capacity(BATCH);
            let mut bt_flat = Vec::with_capacity(BATCH * BLOCKS_PER_SEQ);
            let mut bt_cpu = Vec::with_capacity(BATCH);
            let mut ctx_u32 = Vec::with_capacity(BATCH);
            let mut ctx_usize = Vec::with_capacity(BATCH);
            for &s in &bench_order {
                let pos = plan_offsets[s];
                let blks = seq_blocks(s);
                slot_vals
                    .push((blks[pos / BLOCK_SIZE] as usize * BLOCK_SIZE + pos % BLOCK_SIZE) as i64);
                bt_flat.extend_from_slice(&blks);
                bt_cpu.push(blks);
                ctx_u32.push((pos + 1) as u32);
                ctx_usize.push(pos + 1);
            }
            let mut meta = PagedAttentionInputMetadata::dummy(&dev)?;
            meta.block_size = Some(BLOCK_SIZE);
            meta.is_first_prompt_chunk = false;
            meta.slot_mappings =
                HashMap::from([(loc, Tensor::from_vec(slot_vals, (BATCH, 1), &dev)?)]);
            meta.block_tables = Some(HashMap::from([(
                loc,
                Tensor::from_vec(bt_flat, (BATCH, BLOCKS_PER_SEQ), &dev)?,
            )]));
            meta.block_tables_cpu = Some(Arc::new(bt_cpu));
            meta.full_block_tables_cpu = meta.block_tables_cpu.clone();
            meta.slot_real_lens_cpu = Some(vec![1; BATCH]);
            meta.context_lens = Some(HashMap::from([(
                loc,
                Tensor::from_vec(ctx_u32, BATCH, &dev)?,
            )]));
            meta.max_context_len = Some(BLOCKS_PER_SEQ * BLOCK_SIZE);
            meta.paged_context_lens_cpu = Some(ctx_usize);
            meta.decode_tokens_cpu = Some(active_toks.clone());
            bench_priors.push(active_priors);
            bench_ids.push(Tensor::from_vec(active_toks, (BATCH, 1), &dev)?);
            bench_metas.push(meta);
            bench_offsets.push(active_offsets);
            for &s in &bench_order {
                plan_histories[s].push(plan_toks[s]);
                plan_offsets[s] += 1;
                plan_toks[s] =
                    ((plan_toks[s] as usize + step_idx + s + 1) % (B_VOCAB - 1) + 1) as u32;
            }
        }
        {
            let mut hc = graph_model.cache.hybrid();
            hc.set_state_indices(Some(bench_rec_idx.clone()));
            hc.set_state_indices_host(Some(bench_rec_slots.clone()));
        }
        {
            let mut hc = eager_model.cache.hybrid();
            hc.set_state_indices(Some(bench_rec_idx.clone()));
            hc.set_state_indices_host(Some(bench_rec_slots.clone()));
        }
        let mut graph_bench_out = Vec::with_capacity(BENCH_STEPS);
        dev.synchronize()?;
        let t_graph = std::time::Instant::now();
        for i in 0..BENCH_STEPS {
            let entry = &mut entries[0];
            let embed = graph_model.compute_decode_ngram_embed_pinned_with_host(
                &bench_priors[i],
                &bench_ids[i],
                bench_metas[i].decode_tokens_cpu.as_deref(),
                None,
                &crate::memory::RequestMemoryScope::all(),
            )?;
            entry.input_ids.set(&bench_ids[i])?;
            entry.ngram_embed.set(&embed)?;
            entry.meta_buffers.copy_from_with_recurrent(
                &bench_metas[i],
                &bench_offsets[i],
                Some(&bench_rec_idx),
            )?;
            entry.graph.launch()?;
            graph_model.advance_hybrid_seqlen_offset(&bench_offsets[i], 1);
            graph_bench_out.push(entry.logits.copy()?);
        }
        dev.synchronize()?;
        let graph_us = t_graph.elapsed().as_secs_f64() * 1e6 / BENCH_STEPS as f64;

        let mut eager_bench_out = Vec::with_capacity(BENCH_STEPS);
        dev.synchronize()?;
        let t_eager = std::time::Instant::now();
        for i in 0..BENCH_STEPS {
            let out = eager_model.forward(
                &bench_ids[i],
                &bench_priors[i],
                &bench_offsets[i],
                vec![(0, 1); BATCH],
                Some((eager_kv.clone(), &bench_metas[i])),
            )?;
            eager_bench_out.push(out);
        }
        dev.synchronize()?;
        let eager_us = t_eager.elapsed().as_secs_f64() * 1e6 / BENCH_STEPS as f64;

        let mut bench_max_diff = 0.0f32;
        for (i, (eo, go)) in eager_bench_out.iter().zip(&graph_bench_out).enumerate() {
            let ev = eo.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            let gv = go.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            let md = ev
                .iter()
                .zip(&gv)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            bench_max_diff = bench_max_diff.max(md);
            assert!(
                md < 2e-2,
                "Batched Zen7 bench step {i} logit divergence: max_diff={md}"
            );
        }
        for (idx, ((ek, ev), (gk, gv))) in eager_kv.iter().zip(&graph_kv).enumerate() {
            let kd = (&ek.to_dtype(DType::F32)? - &gk.to_dtype(DType::F32)?)?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?;
            let vd = (&ev.to_dtype(DType::F32)? - &gv.to_dtype(DType::F32)?)?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?;
            assert!(
                kd < 1e-3 && vd < 1e-3,
                "Batched KV/index cache divergence at kv[{idx}]: k_max_diff={kd} v_max_diff={vd}"
            );
        }

        eprintln!(
            "[Zen7 GB10 Batched B={BATCH} CUDA Decode Graph] captures={captures} replays={} max_logit_diff={max_logit_diff:.6} bench_max_diff={bench_max_diff:.6} graph={graph_us:.1}us/step eager={eager_us:.1}us/step speedup={:.2}x",
            replays + BENCH_STEPS,
            eager_us / graph_us
        );
        Ok(())
    }

    /// End-to-end CUDA qualification & microbench for long-context batched (`B > 1`) QSA sparse
    /// decode graphs:
    /// 1. `B = 4` mixed dense+sparse context lengths `[128, 2048, 8192, 16384]` + mid-run slot
    ///    permutation `[2, 0, 3, 1]`: verifies `0` graph bailouts, `captures == 1`, exact greedy
    ///    token parity and near-zero `max_logit_diff` vs the legacy serial per-sequence reference.
    /// 2. `B = 8` long-context `16k..32k` (`head_dim = 256`, `heads = 16`, `kv_heads = 2`,
    ///    `idx_heads = 4`, `idx_dim = 128`, `top_k = 2048`, `ratio = 4`): verifies parity +
    ///    measures exact speedup of batched GPU kernel + batched CUDA decode graph vs legacy
    ///    serial `for b in 0..B` eager decode.
    #[cfg(feature = "cuda")]
    #[test]
    fn zen7_batched_sparse_cuda_decode_graph_mixed_lengths_parity_and_speed() -> Result<()> {
        use crate::pipeline::cuda_graph::{
            capture_cuda_graph_with_output, CudaDecodeGraphKey, CudaDecodeGraphMetadataBuffers,
        };
        use crate::pipeline::text_models_inputs_processor::PagedAttentionInputMetadata;
        use hanzo_ml::{Var, D};

        let Ok(dev) = Device::new_cuda_with_stream(0) else {
            return Ok(());
        };
        if let Device::Cuda(cuda) = &dev {
            unsafe { cuda.disable_event_tracking() };
        }
        let Device::Cuda(cuda_dev) = &dev else {
            unreachable!();
        };
        let loc = dev.location();

        const S_VOCAB: usize = 32;
        const S_HIDDEN: usize = 64;
        const S_STREAMS: usize = 2;
        const S_RANK: usize = 8;
        const S_HEADS: usize = 16;
        const S_KV_HEADS: usize = 2;
        const S_HEAD_DIM: usize = 256;
        const S_GDN_V_HEADS: usize = 2;
        const S_GDN_DIM: usize = 128;
        const S_EXPERTS: usize = 4;
        const S_FFN: usize = 64;
        const S_INDEX_HEADS: usize = 4;
        const S_INDEX_DIM: usize = 128;
        const S_TOP_K: usize = 2048;
        const S_RATIO: usize = 4;
        const S_LAYERS: usize = 4;
        const BLOCK_SIZE: usize = 16;
        const CONTEXT_LEN: usize = 65536;

        let build_gguf = |seed: u64| -> Result<Vec<u8>> {
            use gguf_file::Value::{Array, F32, I32, U32, U64};
            let i32s = |v: &[i32]| Array(v.iter().map(|&x| I32(x)).collect());
            let u64s = |v: &[u64]| Array(v.iter().map(|&x| U64(x)).collect());
            let n = |x: usize| U32(x as u32);
            let ratios: Vec<i32> = (0..S_LAYERS)
                .map(|i| if i % 4 == 3 { S_RATIO as i32 } else { 0 })
                .collect();
            let md: HashMap<String, gguf_file::Value> = [
                ("attention.head_count", n(S_HEADS)),
                ("attention.head_count_kv", n(S_KV_HEADS)),
                ("attention.key_length", n(S_HEAD_DIM)),
                ("attention.value_length", n(S_HEAD_DIM)),
                ("attention.layer_norm_rms_epsilon", F32(1e-6)),
                ("attention.indexer.head_count", n(S_INDEX_HEADS)),
                ("attention.indexer.key_length", n(S_INDEX_DIM)),
                ("attention.indexer.top_k", n(S_TOP_K)),
                ("attention.compress_ratios", i32s(&ratios)),
                ("block_count", n(S_LAYERS)),
                ("context_length", n(CONTEXT_LEN)),
                ("embedding_length", n(S_HIDDEN)),
                ("expert_count", n(S_EXPERTS)),
                ("expert_feed_forward_length", n(S_FFN)),
                ("expert_shared_feed_forward_length", n(S_FFN)),
                ("expert_used_count", n(2)),
                ("full_attention_interval", n(4)),
                ("hyper_connection.count", n(S_STREAMS)),
                ("ple.layers", i32s(&[1])),
                ("ple.ngram_size", n(MULT.len())),
                ("ple.heads_per_ngram", n(2)),
                ("ple.eos_token_id", U32(EOS)),
                ("ple.layer_multipliers", u64s(&MULT)),
                ("ple.head_offsets", u64s(&OFFSET)),
                ("ple.head_vocab_sizes", u64s(&SIZE)),
                ("rope.dimension_count", n(64)),
                ("rope.dimension_sections", i32s(&[16, 8, 8, 0])),
                ("rope.freq_base", F32(10_000.0)),
                ("ssm.conv_kernel", n(CONV)),
                ("ssm.group_count", n(1)),
                ("ssm.inner_size", n(S_GDN_V_HEADS * S_GDN_DIM)),
                ("ssm.state_size", n(S_GDN_DIM)),
                ("ssm.time_step_rank", n(S_GDN_V_HEADS)),
            ]
            .into_iter()
            .map(|(k, v)| (format!("{ARCH}.{k}"), v))
            .collect();

            let mut rng = StdRng::seed_from_u64(seed);
            let width = S_STREAMS * S_HIDDEN;
            let embed_w = SIZE.len() * ROW;
            let table_rows = (OFFSET[3] + SIZE[3]) as usize;
            let mut specs: Vec<(String, Vec<usize>, GgmlDType, f32)> = vec![
                (
                    "token_embd.weight".into(),
                    vec![S_VOCAB, S_HIDDEN],
                    GgmlDType::F32,
                    0.0,
                ),
                (
                    "output.weight".into(),
                    vec![S_VOCAB, S_HIDDEN],
                    GgmlDType::F32,
                    0.0,
                ),
                (
                    "output_hc_norm.weight".into(),
                    vec![width],
                    GgmlDType::F32,
                    1.0,
                ),
                (
                    "output_hc_down.weight".into(),
                    vec![S_RANK, width],
                    GgmlDType::F32,
                    0.0,
                ),
                (
                    "output_hc_up.weight".into(),
                    vec![width, S_RANK],
                    GgmlDType::F32,
                    0.0,
                ),
                (
                    "per_layer_token_embd.weight".into(),
                    vec![table_rows, ROW],
                    GgmlDType::F32,
                    0.0,
                ),
            ];
            for i in 0..S_LAYERS {
                let b = |name: &str| format!("blk.{i}.{name}");
                for p in ["hc_attn", "hc_ffn"] {
                    specs.push((
                        b(&format!("{p}_norm.weight")),
                        vec![width],
                        GgmlDType::F32,
                        1.0,
                    ));
                    specs.push((
                        b(&format!("{p}_down.weight")),
                        vec![S_RANK, width],
                        GgmlDType::F32,
                        0.0,
                    ));
                    specs.push((
                        b(&format!("{p}_up.weight")),
                        vec![width, S_RANK],
                        GgmlDType::F32,
                        0.0,
                    ));
                    specs.push((
                        b(&format!("{p}_inject.weight")),
                        vec![S_STREAMS, width],
                        GgmlDType::F32,
                        0.0,
                    ));
                }
                if i == 1 {
                    specs.push((
                        b("ple_key.weight"),
                        vec![width, embed_w],
                        GgmlDType::F32,
                        0.0,
                    ));
                    specs.push((
                        b("ple_value.weight"),
                        vec![S_HIDDEN, embed_w],
                        GgmlDType::F32,
                        0.0,
                    ));
                    specs.push((b("ple_norm_query.weight"), vec![width], GgmlDType::F32, 1.0));
                    specs.push((b("ple_norm_key.weight"), vec![width], GgmlDType::F32, 1.0));
                    specs.push((b("ple_norm_conv.weight"), vec![width], GgmlDType::F32, 1.0));
                    specs.push((
                        b("ple_conv1d.weight"),
                        vec![width, CONV],
                        GgmlDType::F32,
                        0.0,
                    ));
                }
                if i % 4 == 3 {
                    specs.push((
                        b("attn_q.weight"),
                        vec![2 * S_HEADS * S_HEAD_DIM, S_HIDDEN],
                        GgmlDType::F32,
                        0.0,
                    ));
                    specs.push((
                        b("attn_k.weight"),
                        vec![S_KV_HEADS * S_HEAD_DIM, S_HIDDEN],
                        GgmlDType::F32,
                        0.0,
                    ));
                    specs.push((
                        b("attn_v.weight"),
                        vec![S_KV_HEADS * S_HEAD_DIM, S_HIDDEN],
                        GgmlDType::F32,
                        0.0,
                    ));
                    specs.push((
                        b("attn_output.weight"),
                        vec![S_HIDDEN, S_HEADS * S_HEAD_DIM],
                        GgmlDType::F32,
                        0.0,
                    ));
                    specs.push((
                        b("attn_q_norm.weight"),
                        vec![S_HEAD_DIM],
                        GgmlDType::F32,
                        1.0,
                    ));
                    specs.push((
                        b("attn_k_norm.weight"),
                        vec![S_HEAD_DIM],
                        GgmlDType::F32,
                        1.0,
                    ));
                    specs.push((
                        b("indexer.q_proj.weight"),
                        vec![S_INDEX_HEADS * S_INDEX_DIM, S_HIDDEN],
                        GgmlDType::F32,
                        0.0,
                    ));
                    specs.push((
                        b("indexer.k_proj.weight"),
                        vec![S_INDEX_DIM, S_HIDDEN],
                        GgmlDType::F32,
                        0.0,
                    ));
                    specs.push((
                        b("indexer.q_norm.weight"),
                        vec![S_INDEX_DIM],
                        GgmlDType::F32,
                        1.0,
                    ));
                    specs.push((
                        b("indexer.k_norm.weight"),
                        vec![S_INDEX_DIM],
                        GgmlDType::F32,
                        1.0,
                    ));
                } else {
                    let qkv = 2 * S_GDN_DIM + S_GDN_V_HEADS * S_GDN_DIM;
                    specs.push((
                        b("attn_qkv.weight"),
                        vec![qkv, S_HIDDEN],
                        GgmlDType::F32,
                        0.0,
                    ));
                    specs.push((
                        b("attn_gate.weight"),
                        vec![S_GDN_V_HEADS * S_GDN_DIM, S_HIDDEN],
                        GgmlDType::F32,
                        0.0,
                    ));
                    specs.push((
                        b("ssm_beta.weight"),
                        vec![S_GDN_V_HEADS, S_HIDDEN],
                        GgmlDType::F32,
                        0.0,
                    ));
                    specs.push((
                        b("ssm_alpha.weight"),
                        vec![S_GDN_V_HEADS, S_HIDDEN],
                        GgmlDType::F32,
                        0.0,
                    ));
                    specs.push((b("ssm_conv1d.weight"), vec![CONV, qkv], GgmlDType::F32, 0.0));
                    specs.push((b("ssm_dt.bias"), vec![S_GDN_V_HEADS], GgmlDType::F32, 0.0));
                    specs.push((b("ssm_a"), vec![S_GDN_V_HEADS], GgmlDType::F32, -0.5));
                    specs.push((b("ssm_norm.weight"), vec![S_GDN_DIM], GgmlDType::F32, 1.0));
                    specs.push((
                        b("ssm_out.weight"),
                        vec![S_HIDDEN, S_GDN_V_HEADS * S_GDN_DIM],
                        GgmlDType::F32,
                        0.0,
                    ));
                }
                specs.push((
                    b("ffn_gate_inp.weight"),
                    vec![S_EXPERTS, S_HIDDEN],
                    GgmlDType::F32,
                    0.0,
                ));
                specs.push((
                    b("ffn_gate_exps.weight"),
                    vec![S_EXPERTS, S_FFN, S_HIDDEN],
                    GgmlDType::Q8_0,
                    0.0,
                ));
                specs.push((
                    b("ffn_up_exps.weight"),
                    vec![S_EXPERTS, S_FFN, S_HIDDEN],
                    GgmlDType::Q8_0,
                    0.0,
                ));
                specs.push((
                    b("ffn_down_exps.weight"),
                    vec![S_EXPERTS, S_HIDDEN, S_FFN],
                    GgmlDType::Q8_0,
                    0.0,
                ));
                specs.push((
                    b("ffn_gate_shexp.weight"),
                    vec![S_FFN, S_HIDDEN],
                    GgmlDType::F32,
                    0.0,
                ));
                specs.push((
                    b("ffn_up_shexp.weight"),
                    vec![S_FFN, S_HIDDEN],
                    GgmlDType::F32,
                    0.0,
                ));
                specs.push((
                    b("ffn_down_shexp.weight"),
                    vec![S_HIDDEN, S_FFN],
                    GgmlDType::F32,
                    0.0,
                ));
                specs.push((
                    b("ffn_gate_inp_shexp.weight"),
                    vec![1, S_HIDDEN],
                    GgmlDType::F32,
                    0.0,
                ));
            }
            let quantized: Vec<(String, QTensor)> = specs
                .into_iter()
                .map(|(name, shape, dt, shift)| {
                    let count: usize = shape.iter().product();
                    let data: Vec<f32> = (0..count)
                        .map(|_| shift + rng.random_range(-0.12f32..0.12))
                        .collect();
                    let t = Tensor::from_vec(data, shape, &Device::Cpu)?;
                    Ok((name, QTensor::quantize(&t, dt)?))
                })
                .collect::<Result<_>>()?;
            let arch = gguf_file::Value::String(ARCH.into());
            let mut kv: Vec<(&str, &gguf_file::Value)> = vec![("general.architecture", &arch)];
            kv.extend(md.iter().map(|(k, v)| (k.as_str(), v)));
            let named: Vec<(&str, &QTensor)> =
                quantized.iter().map(|(n, t)| (n.as_str(), t)).collect();
            let mut file = Cursor::new(Vec::new());
            gguf_file::write(&mut file, &kv, &named)?;
            Ok(file.into_inner())
        };

        let bytes = build_gguf(0x50a2_b008)?;
        let x = 16 / DType::BF16.size_in_bytes();

        let load_model_only = |batch: usize| -> Result<(ModelWeights, Vec<u32>)> {
            let mut file = Cursor::new(bytes.clone());
            let mut readers = [&mut file];
            let ct = Content::from_readers(&mut readers)?;
            let model = ModelWeights::from_gguf(
                ct,
                &dev,
                Box::new(DummyDeviceMapper {
                    nm_device: dev.clone(),
                }),
                AttentionImplementation::PagedAttention,
                DType::BF16,
            )?;
            let mut slots = Vec::with_capacity(batch);
            {
                let mut cache = model.cache.hybrid();
                for _ in 0..batch {
                    slots.push(cache.allocate_seq().expect("recurrent slot") as u32);
                }
            }
            Ok((model, slots))
        };

        let make_seeded_kv = |num_blocks: usize| -> Result<Vec<(Tensor, Tensor)>> {
            let k_main = Tensor::randn(
                0.0f32,
                0.15,
                (num_blocks, S_KV_HEADS, S_HEAD_DIM / x, BLOCK_SIZE, x),
                &dev,
            )?
            .to_dtype(DType::BF16)?;
            let v_main = Tensor::randn(
                0.0f32,
                0.15,
                (num_blocks, S_KV_HEADS, S_HEAD_DIM, BLOCK_SIZE),
                &dev,
            )?
            .to_dtype(DType::BF16)?;
            let k_idx = Tensor::randn(
                0.0f32,
                0.15,
                (num_blocks, 1, S_INDEX_DIM / x, BLOCK_SIZE, x),
                &dev,
            )?
            .to_dtype(DType::BF16)?;
            let v_idx =
                Tensor::randn(0.0f32, 0.15, (num_blocks, 1, S_INDEX_DIM, BLOCK_SIZE), &dev)?
                    .to_dtype(DType::BF16)?;
            Ok(vec![(k_main, v_main), (k_idx, v_idx)])
        };
        let clone_kv = |kv: &[(Tensor, Tensor)]| -> Result<Vec<(Tensor, Tensor)>> {
            kv.iter().map(|(k, v)| Ok((k.copy()?, v.copy()?))).collect()
        };

        struct BatchedGraphEntry {
            key: CudaDecodeGraphKey,
            graph: crate::pipeline::cuda_graph::CudaGraphHandle,
            input_ids: Var,
            ngram_embed: Var,
            meta_buffers: CudaDecodeGraphMetadataBuffers,
            _meta: PagedAttentionInputMetadata,
            logits: Tensor,
        }

        // === Part 1: B = 4 mixed dense+sparse [128, 2048, 8192, 16384] + mid-run slot permutation ===
        {
            const BATCH: usize = 4;
            let start_offsets = [127usize, 2047, 8191, 16383]; // ctx_lens = [128, 2048, 8192, 16384]
            let table_stride = 1040usize; // > 16384/16 + 16 steps
            let per_seq_blocks: Vec<usize> = start_offsets
                .iter()
                .map(|&o| (o + 32).div_ceil(BLOCK_SIZE))
                .collect();
            let total_blocks: usize = per_seq_blocks.iter().sum::<usize>() + 4;
            let mut seq_block_tables: Vec<Vec<u32>> = Vec::with_capacity(BATCH);
            let mut next_blk = 0u32;
            for &cnt in &per_seq_blocks {
                let mut row = vec![0u32; table_stride];
                for i in 0..cnt {
                    row[i] = next_blk;
                    next_blk += 1;
                }
                seq_block_tables.push(row);
            }

            let base_kv = make_seeded_kv(total_blocks)?;
            let serial_kv = clone_kv(&base_kv)?;
            let graph_kv = base_kv;
            let (serial_model, slots_base) = load_model_only(BATCH)?;
            let (graph_model, slots_graph) = load_model_only(BATCH)?;
            assert_eq!(slots_base, slots_graph);
            let qsa_cfg = graph_model.qsa_config().expect("QSA config");

            // Warm GDN/PLE recurrent states identically with a 4-token prefill per sequence.
            let mut rng = StdRng::seed_from_u64(0x4128_16384);
            let mut histories: Vec<Vec<u32>> = (0..BATCH)
                .map(|_| {
                    (0..4)
                        .map(|_| rng.random_range(1..S_VOCAB as u32))
                        .collect()
                })
                .collect();
            let mut next_toks = vec![1u32; BATCH];
            for s in 0..BATCH {
                let p_toks = &histories[s];
                let slot_vals: Vec<i64> = (0..p_toks.len())
                    .map(|p| (seq_block_tables[s][0] as usize * BLOCK_SIZE + p) as i64)
                    .collect();
                let mut meta = PagedAttentionInputMetadata::dummy(&dev)?;
                meta.block_size = Some(BLOCK_SIZE);
                meta.is_first_prompt_chunk = true;
                meta.slot_mappings =
                    HashMap::from([(loc, Tensor::from_vec(slot_vals, (1, p_toks.len()), &dev)?)]);
                meta.block_tables = Some(HashMap::from([(
                    loc,
                    Tensor::from_vec(seq_block_tables[s].clone(), (1, table_stride), &dev)?,
                )]));
                meta.block_tables_cpu = Some(Arc::new(vec![seq_block_tables[s].clone()]));
                meta.full_block_tables_cpu = meta.block_tables_cpu.clone();
                meta.slot_real_lens_cpu = Some(vec![p_toks.len()]);
                meta.context_lens = Some(HashMap::from([(
                    loc,
                    Tensor::from_vec(vec![p_toks.len() as u32], 1, &dev)?,
                )]));
                meta.max_context_len = Some(table_stride * BLOCK_SIZE);
                meta.paged_context_lens_cpu = Some(vec![p_toks.len()]);
                let ids = Tensor::from_vec(p_toks.clone(), (1, p_toks.len()), &dev)?;
                for (m, kv) in [(&serial_model, &serial_kv), (&graph_model, &graph_kv)] {
                    let mut hc = m.cache.hybrid();
                    hc.set_state_indices(Some(Tensor::new(&[slots_base[s]], &dev)?));
                    hc.set_state_indices_host(Some(vec![slots_base[s]]));
                    drop(hc);
                    let out = m.forward(
                        &ids,
                        &[vec![]],
                        &[0],
                        vec![(p_toks.len() - 1, 1)],
                        Some((kv.clone(), &meta)),
                    )?;
                    if std::ptr::eq(m, &serial_model) {
                        next_toks[s] = out.argmax(D::Minus1)?.flatten_all()?.to_vec1::<u32>()?[0];
                    }
                }
            }
            dev.synchronize()?;

            let mut offsets = start_offsets.to_vec();
            let mut entries: Vec<BatchedGraphEntry> = Vec::new();
            let mut captures = 0usize;
            let mut replays = 0usize;
            let mut bailouts = 0usize;
            let mut max_logit_diff = 0.0f32;

            for step_idx in 0..16usize {
                let order: [usize; BATCH] = if step_idx < 8 {
                    [0, 1, 2, 3]
                } else {
                    [2, 0, 3, 1]
                };
                let active_slots: Vec<u32> = order.iter().map(|&s| slots_base[s]).collect();
                let active_offsets: Vec<usize> = order.iter().map(|&s| offsets[s]).collect();
                let active_toks: Vec<u32> = order.iter().map(|&s| next_toks[s]).collect();
                let active_priors: Vec<Vec<u32>> = order
                    .iter()
                    .map(|&s| {
                        let h = &histories[s];
                        h[h.len().saturating_sub(MULT.len() - 1)..].to_vec()
                    })
                    .collect();

                let mut slot_map_vals = Vec::with_capacity(BATCH);
                let mut bt_flat = Vec::with_capacity(BATCH * table_stride);
                let mut bt_cpu = Vec::with_capacity(BATCH);
                let mut ctx_lens_u32 = Vec::with_capacity(BATCH);
                let mut ctx_lens_usize = Vec::with_capacity(BATCH);
                for (&s, &pos) in order.iter().zip(&active_offsets) {
                    let blks = &seq_block_tables[s];
                    let phys_slot = blks[pos / BLOCK_SIZE] as usize * BLOCK_SIZE + pos % BLOCK_SIZE;
                    slot_map_vals.push(phys_slot as i64);
                    bt_flat.extend_from_slice(blks);
                    bt_cpu.push(blks.clone());
                    ctx_lens_u32.push((pos + 1) as u32);
                    ctx_lens_usize.push(pos + 1);
                }
                let mut meta = PagedAttentionInputMetadata::dummy(&dev)?;
                meta.block_size = Some(BLOCK_SIZE);
                meta.is_first_prompt_chunk = false;
                meta.slot_mappings =
                    HashMap::from([(loc, Tensor::from_vec(slot_map_vals, (BATCH, 1), &dev)?)]);
                meta.block_tables = Some(HashMap::from([(
                    loc,
                    Tensor::from_vec(bt_flat, (BATCH, table_stride), &dev)?,
                )]));
                meta.block_tables_cpu = Some(Arc::new(bt_cpu));
                meta.full_block_tables_cpu = meta.block_tables_cpu.clone();
                meta.slot_real_lens_cpu = Some(vec![1; BATCH]);
                meta.block_table_signature = Some(vec![step_idx as u64 + 1]);
                meta.context_lens = Some(HashMap::from([(
                    loc,
                    Tensor::from_vec(ctx_lens_u32, (BATCH,), &dev)?,
                )]));
                meta.max_context_len = Some(table_stride * BLOCK_SIZE);
                meta.paged_context_lens_cpu = Some(ctx_lens_usize);
                meta.decode_tokens_cpu = Some(active_toks.clone());

                let ids = Tensor::from_vec(active_toks.clone(), (BATCH, 1), &dev)?;
                let slots_t = Tensor::from_vec(active_slots.clone(), (BATCH,), &dev)?;
                for m in [&serial_model, &graph_model] {
                    let mut hc = m.cache.hybrid();
                    hc.set_state_indices(Some(slots_t.clone()));
                    hc.set_state_indices_host(Some(active_slots.clone()));
                }
                if !graph_model.can_use_decode_graph(&active_offsets) {
                    bailouts += 1;
                }
                assert!(
                    graph_model.can_use_decode_graph(&active_offsets),
                    "step {step_idx}: batched mixed sparse decode must be graph-eligible"
                );
                let active_rec_idx = graph_model
                    .active_recurrent_state_indices()
                    .expect("B>1 active_recurrent_state_indices");

                // True legacy serial per-sequence reference step.
                let serial_logits =
                    crate::cuda::qsa::with_qsa_cuda_batched_decode_disabled(|| {
                        serial_model.forward(
                            &ids,
                            &active_priors,
                            &active_offsets,
                            vec![(0, 1); BATCH],
                            Some((serial_kv.clone(), &meta)),
                        )
                    })?;

                // Batched sparse CUDA decode graph step.
                let key = CudaDecodeGraphKey::new(&ids, &meta, BLOCK_SIZE)?
                    .with_recurrent_slot(graph_model.active_recurrent_slot())
                    .with_recurrent_pool_gen(graph_model.recurrent_pool_generation())
                    .with_qsa_mode(Some(qsa_cfg), &active_offsets, &meta, BLOCK_SIZE);
                let embed = graph_model.compute_decode_ngram_embed_pinned_with_host(
                    &active_priors,
                    &ids,
                    meta.decode_tokens_cpu.as_deref(),
                    None,
                    &crate::memory::RequestMemoryScope::all(),
                )?;
                let graph_logits = if let Some(idx) = entries.iter().position(|e| e.key == key) {
                    let entry = &mut entries[idx];
                    entry.input_ids.set(&ids)?;
                    entry.ngram_embed.set(&embed)?;
                    entry.meta_buffers.copy_from_with_recurrent(
                        &meta,
                        &active_offsets,
                        Some(&active_rec_idx),
                    )?;
                    entry.graph.launch()?;
                    graph_model.advance_hybrid_seqlen_offset(&active_offsets, 1);
                    replays += 1;
                    entry.logits.clone()
                } else {
                    let (meta_buffers, rebound_meta) =
                        CudaDecodeGraphMetadataBuffers::new_with_qsa_and_recurrent(
                            &meta,
                            &active_offsets,
                            BLOCK_SIZE,
                            Some(qsa_cfg),
                            Some(&active_rec_idx),
                        )?;
                    let _htod = cuda_dev.enable_cuda_graph_htod_cache();
                    let warmup = graph_model.forward_decode_graph(
                        &ids,
                        &embed,
                        &active_offsets,
                        vec![(0, 1); BATCH],
                        Some((graph_kv.clone(), &rebound_meta)),
                    )?;
                    dev.synchronize()?;
                    let input_var = Var::from_tensor(&ids)?;
                    let embed_var = Var::from_tensor(&embed)?;
                    let g_ids = input_var.as_detached_tensor();
                    let g_embed = embed_var.as_detached_tensor();
                    let (graph, logits) = capture_cuda_graph_with_output(&dev, &warmup, || {
                        graph_model.forward_decode_graph(
                            &g_ids,
                            &g_embed,
                            &active_offsets,
                            vec![(0, 1); BATCH],
                            Some((graph_kv.clone(), &rebound_meta)),
                        )
                    })?;
                    entries.push(BatchedGraphEntry {
                        key,
                        graph,
                        input_ids: input_var,
                        ngram_embed: embed_var,
                        meta_buffers,
                        _meta: rebound_meta,
                        logits,
                    });
                    captures += 1;
                    warmup
                };
                dev.synchronize()?;

                let sv = serial_logits
                    .to_dtype(DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                let gv = graph_logits
                    .to_dtype(DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                let md = sv
                    .iter()
                    .zip(&gv)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                max_logit_diff = max_logit_diff.max(md);
                let s_arg = serial_logits
                    .argmax(D::Minus1)?
                    .flatten_all()?
                    .to_vec1::<u32>()?;
                let g_arg = graph_logits
                    .argmax(D::Minus1)?
                    .flatten_all()?
                    .to_vec1::<u32>()?;
                assert_eq!(
                    g_arg, s_arg,
                    "B=4 mixed sparse graph token mismatch step={step_idx} order={order:?} max_diff={md}"
                );
                assert!(
                    md < 2e-2,
                    "B=4 mixed sparse graph logit divergence step={step_idx}: max_diff={md}"
                );

                for (row, &s) in order.iter().enumerate() {
                    histories[s].push(next_toks[s]);
                    offsets[s] += 1;
                    next_toks[s] = s_arg[row];
                }
            }
            assert_eq!(bailouts, 0, "expected 0 graph bailouts");
            assert_eq!(
                captures, 1,
                "expected ONE captured batched sparse graph across all 16 mixed steps + slot permutation, got {captures}"
            );
            assert_eq!(replays, 15);
            eprintln!(
                "[Zen7 Batched Sparse B=4 Mixed [128,2048,8192,16384]] bailouts={bailouts} captures={captures} replays={replays} max_logit_diff={max_logit_diff:.6}"
            );
        }

        // === Part 2: B = 8 at 16k..32k parity + microbench (serial eager vs batched kernel vs graph) ===
        {
            const BATCH: usize = 8;
            const BENCH_STEPS: usize = 24;
            let start_offsets = [16383usize, 18431, 20479, 22527, 24575, 26623, 28671, 32767];
            let table_stride = 2064usize; // > (32768 + 64) / 16
                                          // Share a 2064-block pool with per-sequence rotated logical->physical mapping
                                          // so total test VRAM stays modest (~450 MiB) while every sequence sees a unique
                                          // 16k..32k physical page table!
            let total_blocks = table_stride;
            let seq_block_tables: Vec<Vec<u32>> = (0..BATCH)
                .map(|s| {
                    let shift = s * 257;
                    (0..table_stride)
                        .map(|i| ((i + shift) % total_blocks) as u32)
                        .collect()
                })
                .collect();

            let base_kv = make_seeded_kv(total_blocks)?;
            let serial_kv = clone_kv(&base_kv)?;
            let batched_kv = clone_kv(&base_kv)?;
            let graph_kv = base_kv;
            let (serial_model, slots_base) = load_model_only(BATCH)?;
            let (batched_model, _) = load_model_only(BATCH)?;
            let (graph_model, _) = load_model_only(BATCH)?;
            let qsa_cfg = graph_model.qsa_config().expect("QSA config");

            let slots_t = Tensor::from_vec(slots_base.clone(), (BATCH,), &dev)?;
            for m in [&serial_model, &batched_model, &graph_model] {
                let mut hc = m.cache.hybrid();
                hc.set_state_indices(Some(slots_t.clone()));
                hc.set_state_indices_host(Some(slots_base.clone()));
            }

            let mut rng = StdRng::seed_from_u64(0x8816_32768);
            let mut histories: Vec<Vec<u32>> = (0..BATCH)
                .map(|_| {
                    (0..4)
                        .map(|_| rng.random_range(1..S_VOCAB as u32))
                        .collect()
                })
                .collect();
            let mut next_toks: Vec<u32> = (0..BATCH)
                .map(|_| rng.random_range(1..S_VOCAB as u32))
                .collect();
            // Warm GDN/PLE recurrent states identically with a 4-token prefill per sequence
            // so `hybrid.seqlen_offset >= 1` before steady-state decode graph capture.
            for s in 0..BATCH {
                let p_toks = &histories[s];
                let slot_vals: Vec<i64> = (0..p_toks.len())
                    .map(|p| (seq_block_tables[s][0] as usize * BLOCK_SIZE + p) as i64)
                    .collect();
                let mut meta = PagedAttentionInputMetadata::dummy(&dev)?;
                meta.block_size = Some(BLOCK_SIZE);
                meta.is_first_prompt_chunk = true;
                meta.slot_mappings =
                    HashMap::from([(loc, Tensor::from_vec(slot_vals, (1, p_toks.len()), &dev)?)]);
                meta.block_tables = Some(HashMap::from([(
                    loc,
                    Tensor::from_vec(seq_block_tables[s].clone(), (1, table_stride), &dev)?,
                )]));
                meta.block_tables_cpu = Some(Arc::new(vec![seq_block_tables[s].clone()]));
                meta.full_block_tables_cpu = meta.block_tables_cpu.clone();
                meta.slot_real_lens_cpu = Some(vec![p_toks.len()]);
                meta.context_lens = Some(HashMap::from([(
                    loc,
                    Tensor::from_vec(vec![p_toks.len() as u32], 1, &dev)?,
                )]));
                meta.max_context_len = Some(table_stride * BLOCK_SIZE);
                meta.paged_context_lens_cpu = Some(vec![p_toks.len()]);
                let ids = Tensor::from_vec(p_toks.clone(), (1, p_toks.len()), &dev)?;
                for (m, kv) in [
                    (&serial_model, &serial_kv),
                    (&batched_model, &batched_kv),
                    (&graph_model, &graph_kv),
                ] {
                    let mut hc = m.cache.hybrid();
                    hc.set_state_indices(Some(Tensor::new(&[slots_base[s]], &dev)?));
                    hc.set_state_indices_host(Some(vec![slots_base[s]]));
                    drop(hc);
                    let _ = m.forward(
                        &ids,
                        &[vec![]],
                        &[0],
                        vec![(p_toks.len() - 1, 1)],
                        Some((kv.clone(), &meta)),
                    )?;
                }
            }
            for m in [&serial_model, &batched_model, &graph_model] {
                let mut hc = m.cache.hybrid();
                hc.set_state_indices(Some(slots_t.clone()));
                hc.set_state_indices_host(Some(slots_base.clone()));
            }
            dev.synchronize()?;
            let mut offsets = start_offsets.to_vec();

            // Pre-build 4 warmup/parity steps + BENCH_STEPS timed steps.
            let total_steps = 4 + BENCH_STEPS;
            let mut step_priors = Vec::with_capacity(total_steps);
            let mut step_ids = Vec::with_capacity(total_steps);
            let mut step_metas = Vec::with_capacity(total_steps);
            let mut step_offsets = Vec::with_capacity(total_steps);
            for step_idx in 0..total_steps {
                let active_offsets = offsets.clone();
                let active_toks = next_toks.clone();
                let active_priors: Vec<Vec<u32>> = histories
                    .iter()
                    .map(|h| h[h.len().saturating_sub(MULT.len() - 1)..].to_vec())
                    .collect();
                let mut slot_vals = Vec::with_capacity(BATCH);
                let mut bt_flat = Vec::with_capacity(BATCH * table_stride);
                let mut bt_cpu = Vec::with_capacity(BATCH);
                let mut ctx_u32 = Vec::with_capacity(BATCH);
                let mut ctx_usize = Vec::with_capacity(BATCH);
                for (s, &pos) in active_offsets.iter().enumerate() {
                    let blks = &seq_block_tables[s];
                    slot_vals.push(
                        (blks[pos / BLOCK_SIZE] as usize * BLOCK_SIZE + pos % BLOCK_SIZE) as i64,
                    );
                    bt_flat.extend_from_slice(blks);
                    bt_cpu.push(blks.clone());
                    ctx_u32.push((pos + 1) as u32);
                    ctx_usize.push(pos + 1);
                }
                let mut meta = PagedAttentionInputMetadata::dummy(&dev)?;
                meta.block_size = Some(BLOCK_SIZE);
                meta.is_first_prompt_chunk = false;
                meta.slot_mappings =
                    HashMap::from([(loc, Tensor::from_vec(slot_vals, (BATCH, 1), &dev)?)]);
                meta.block_tables = Some(HashMap::from([(
                    loc,
                    Tensor::from_vec(bt_flat, (BATCH, table_stride), &dev)?,
                )]));
                meta.block_tables_cpu = Some(Arc::new(bt_cpu));
                meta.full_block_tables_cpu = meta.block_tables_cpu.clone();
                meta.slot_real_lens_cpu = Some(vec![1; BATCH]);
                meta.block_table_signature = Some(vec![1]);
                meta.context_lens = Some(HashMap::from([(
                    loc,
                    Tensor::from_vec(ctx_u32, (BATCH,), &dev)?,
                )]));
                meta.max_context_len = Some(table_stride * BLOCK_SIZE);
                meta.paged_context_lens_cpu = Some(ctx_usize);
                meta.decode_tokens_cpu = Some(active_toks.clone());
                step_priors.push(active_priors);
                step_ids.push(Tensor::from_vec(active_toks, (BATCH, 1), &dev)?);
                step_metas.push(meta);
                step_offsets.push(active_offsets);
                for s in 0..BATCH {
                    histories[s].push(next_toks[s]);
                    offsets[s] += 1;
                    next_toks[s] =
                        ((next_toks[s] as usize + step_idx + s + 1) % (S_VOCAB - 1) + 1) as u32;
                }
            }

            // Capture ONE batched sparse graph on step 0.
            assert!(graph_model.can_use_decode_graph(&step_offsets[0]));
            let active_rec_idx = graph_model
                .active_recurrent_state_indices()
                .expect("B=8 active_recurrent_state_indices");
            let key0 = CudaDecodeGraphKey::new(&step_ids[0], &step_metas[0], BLOCK_SIZE)?
                .with_recurrent_slot(graph_model.active_recurrent_slot())
                .with_recurrent_pool_gen(graph_model.recurrent_pool_generation())
                .with_qsa_mode(Some(qsa_cfg), &step_offsets[0], &step_metas[0], BLOCK_SIZE);
            let (mut meta_buffers, rebound_meta) =
                CudaDecodeGraphMetadataBuffers::new_with_qsa_and_recurrent(
                    &step_metas[0],
                    &step_offsets[0],
                    BLOCK_SIZE,
                    Some(qsa_cfg),
                    Some(&active_rec_idx),
                )?;
            let embed0 = graph_model.compute_decode_ngram_embed_pinned_with_host(
                &step_priors[0],
                &step_ids[0],
                step_metas[0].decode_tokens_cpu.as_deref(),
                None,
                &crate::memory::RequestMemoryScope::all(),
            )?;
            let (graph, graph_out_t, input_var, embed_var, warmup_graph_logits) = {
                let _htod = cuda_dev.enable_cuda_graph_htod_cache();
                let warmup = graph_model.forward_decode_graph(
                    &step_ids[0],
                    &embed0,
                    &step_offsets[0],
                    vec![(0, 1); BATCH],
                    Some((graph_kv.clone(), &rebound_meta)),
                )?;
                dev.synchronize()?;
                let input_var = Var::from_tensor(&step_ids[0])?;
                let embed_var = Var::from_tensor(&embed0)?;
                let g_ids = input_var.as_detached_tensor();
                let g_embed = embed_var.as_detached_tensor();
                let (graph, logits) = capture_cuda_graph_with_output(&dev, &warmup, || {
                    graph_model.forward_decode_graph(
                        &g_ids,
                        &g_embed,
                        &step_offsets[0],
                        vec![(0, 1); BATCH],
                        Some((graph_kv.clone(), &rebound_meta)),
                    )
                })?;
                (graph, logits, input_var, embed_var, warmup)
            };
            let _keep_rebound = rebound_meta;

            // Verify parity across steps 0..4 (covering all 4 QSA phases mod 4!).
            let mut max_diff_b8 = 0.0f32;
            for i in 0..4usize {
                assert!(graph_model.can_use_decode_graph(&step_offsets[i]));
                let key_i = CudaDecodeGraphKey::new(&step_ids[i], &step_metas[i], BLOCK_SIZE)?
                    .with_recurrent_slot(graph_model.active_recurrent_slot())
                    .with_recurrent_pool_gen(graph_model.recurrent_pool_generation())
                    .with_qsa_mode(Some(qsa_cfg), &step_offsets[i], &step_metas[i], BLOCK_SIZE);
                assert_eq!(
                    key_i, key0,
                    "B=8 sparse graph key must stay constant at step {i}"
                );

                let serial_out = crate::cuda::qsa::with_qsa_cuda_batched_decode_disabled(|| {
                    serial_model.forward(
                        &step_ids[i],
                        &step_priors[i],
                        &step_offsets[i],
                        vec![(0, 1); BATCH],
                        Some((serial_kv.clone(), &step_metas[i])),
                    )
                })?;
                let batched_out = batched_model.forward(
                    &step_ids[i],
                    &step_priors[i],
                    &step_offsets[i],
                    vec![(0, 1); BATCH],
                    Some((batched_kv.clone(), &step_metas[i])),
                )?;
                let graph_out = if i == 0 {
                    warmup_graph_logits.clone()
                } else {
                    let embed = graph_model.compute_decode_ngram_embed_pinned_with_host(
                        &step_priors[i],
                        &step_ids[i],
                        step_metas[i].decode_tokens_cpu.as_deref(),
                        None,
                        &crate::memory::RequestMemoryScope::all(),
                    )?;
                    input_var.set(&step_ids[i])?;
                    embed_var.set(&embed)?;
                    meta_buffers.copy_from_with_recurrent(
                        &step_metas[i],
                        &step_offsets[i],
                        Some(&active_rec_idx),
                    )?;
                    graph.launch()?;
                    graph_model.advance_hybrid_seqlen_offset(&step_offsets[i], 1);
                    graph_out_t.clone()
                };
                dev.synchronize()?;

                let sv = serial_out
                    .to_dtype(DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                let bv = batched_out
                    .to_dtype(DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                let gv = graph_out
                    .to_dtype(DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                let md_b = sv
                    .iter()
                    .zip(&bv)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                let md_g = sv
                    .iter()
                    .zip(&gv)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                max_diff_b8 = max_diff_b8.max(md_b).max(md_g);
                assert!(md_b < 2e-2, "B=8 batched eager diff step {i}: {md_b}");
                assert!(md_g < 2e-2, "B=8 batched graph diff step {i}: {md_g}");
            }

            // Timed microbench over BENCH_STEPS steady-state steps at B=8, ctx=16k..32k.
            dev.synchronize()?;
            let t_serial = std::time::Instant::now();
            crate::cuda::qsa::with_qsa_cuda_batched_decode_disabled(|| -> Result<()> {
                for i in 4..total_steps {
                    let _ = serial_model.forward(
                        &step_ids[i],
                        &step_priors[i],
                        &step_offsets[i],
                        vec![(0, 1); BATCH],
                        Some((serial_kv.clone(), &step_metas[i])),
                    )?;
                }
                Ok(())
            })?;
            dev.synchronize()?;
            let serial_ms = t_serial.elapsed().as_secs_f64() * 1e3 / BENCH_STEPS as f64;

            dev.synchronize()?;
            let t_batched = std::time::Instant::now();
            for i in 4..total_steps {
                let _ = batched_model.forward(
                    &step_ids[i],
                    &step_priors[i],
                    &step_offsets[i],
                    vec![(0, 1); BATCH],
                    Some((batched_kv.clone(), &step_metas[i])),
                )?;
            }
            dev.synchronize()?;
            let batched_ms = t_batched.elapsed().as_secs_f64() * 1e3 / BENCH_STEPS as f64;

            dev.synchronize()?;
            let t_graph = std::time::Instant::now();
            for i in 4..total_steps {
                let embed = graph_model.compute_decode_ngram_embed_pinned_with_host(
                    &step_priors[i],
                    &step_ids[i],
                    step_metas[i].decode_tokens_cpu.as_deref(),
                    None,
                    &crate::memory::RequestMemoryScope::all(),
                )?;
                input_var.set(&step_ids[i])?;
                embed_var.set(&embed)?;
                meta_buffers.copy_from_with_recurrent(
                    &step_metas[i],
                    &step_offsets[i],
                    Some(&active_rec_idx),
                )?;
                graph.launch()?;
                graph_model.advance_hybrid_seqlen_offset(&step_offsets[i], 1);
            }
            dev.synchronize()?;
            let graph_ms = t_graph.elapsed().as_secs_f64() * 1e3 / BENCH_STEPS as f64;

            eprintln!(
                "[Zen7 Batched Sparse B=8 ctx=16k..32k] max_logit_diff={max_diff_b8:.6} | serial_eager={serial_ms:.3}ms/step | batched_eager={batched_ms:.3}ms/step ({:.2}x) | batched_graph={graph_ms:.3}ms/step ({:.2}x vs serial)",
                serial_ms / batched_ms,
                serial_ms / graph_ms
            );
        }

        Ok(())
    }

    #[test]
    fn sparse_memory_overlay_mount_modulates_logits_and_unmount_restores_bit_exact_base(
    ) -> Result<()> {
        use crate::memory::{MemoryBank, MoDEGate, RowQuant};
        let bytes = gguf(17)?;
        let m = model(&bytes)?;
        let overlay = m
            .memory_overlay()
            .expect("zen6 model has PLE memory overlay");
        assert_eq!(m.overlay_rev(), 0);

        let prompt = [1u32, 5, 3, 7];
        let run_clean = |m: &ModelWeights| -> Result<Vec<f32>> {
            m.cache.hybrid().reset();
            let ids = Tensor::from_vec(prompt.to_vec(), (1, prompt.len()), &Device::Cpu)?;
            let logits = m.forward(&ids, &[Vec::new()], &[0], vec![(prompt.len() - 1, 1)], None)?;
            logits.to_dtype(DType::F32)?.flatten_all()?.to_vec1()
        };

        let base_logits = run_clean(&m)?;

        // Build a .hmem bank targeting the exact hashed rows of `prompt`
        let head_width = m.ple_head_width()?;
        let hashed_rows = m.ple_hash_rows(&[], &prompt)?;
        let mut bank = MemoryBank::new(
            "zen7-test-overlay",
            "org/hanzo",
            head_width,
            RowQuant::Int8,
            MoDEGate::Constant { gain: 1.0 },
        );
        let delta: Vec<f32> = (0..head_width)
            .map(|i| if i % 2 == 0 { 1.5 } else { -1.5 })
            .collect();
        for &r in &hashed_rows {
            bank.insert_row(r, &delta)?;
        }

        let rev1 = overlay.mount(bank)?;
        assert_eq!(rev1, 1);
        assert_eq!(m.overlay_rev(), 1);
        let edited_logits = run_clean(&m)?;
        let shift = base_logits
            .iter()
            .zip(&edited_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            shift > 1e-3,
            "mounted SparseMemoryOverlay must measurably modulate output logits (shift={shift:e})"
        );

        // Roll back to rev 0 -> bit-for-bit identical base logits!
        let rev2 = overlay.rollback_to(0)?;
        assert_eq!(rev2, 2);
        assert_eq!(m.overlay_rev(), 2);
        let restored_logits = run_clean(&m)?;
        assert_eq!(
            restored_logits, base_logits,
            "rollback_to(0) must restore bit-identical immutable foundation logits"
        );
        Ok(())
    }

    #[test]
    fn sparse_memory_overlay_contextual_routing_scope_and_snapshot_pinning_e2e() -> Result<()> {
        use crate::memory::{MemoryBank, MoDEGate, RequestMemoryScope, RowQuant};
        let bytes = gguf(23)?;
        let m = model(&bytes)?;
        let overlay = m
            .memory_overlay()
            .expect("zen6 model has PLE memory overlay");
        let prompt = [1u32, 5, 3, 7];

        let run_scoped = |scope: &RequestMemoryScope,
                          snap: Option<Arc<crate::memory::OverlaySnapshot>>|
         -> Result<Vec<f32>> {
            m.cache.hybrid().reset();
            let ids = Tensor::from_vec(prompt.to_vec(), (1, prompt.len()), &Device::Cpu)?;
            let logits = m.forward_with_scope(
                &ids,
                &[Vec::new()],
                &[0],
                vec![(prompt.len() - 1, 1)],
                None,
                scope,
                snap,
            )?;
            logits.to_dtype(DType::F32)?.flatten_all()?.to_vec1()
        };

        let base_logits = run_scoped(&RequestMemoryScope::all(), None)?;

        // Compute the actual token embedding direction of token 7 (last token of prompt)
        let last_emb: Vec<f32> = m
            .tok_embeddings
            .forward(&Tensor::from_vec(vec![7u32], (1, 1), &Device::Cpu)?)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1()?;
        let neg_emb: Vec<f32> = last_emb.iter().map(|&v| -v).collect();

        let head_width = m.ple_head_width()?;
        let ple_fp = m.ple_hash_fingerprint()?;
        assert_eq!(ple_fp.len(), 16);
        let all_rows = m.ple_hash_rows(&[], &prompt)?;
        let heads_per_tok = all_rows.len() / prompt.len();
        // Target ONLY the last token's hashed rows so contextual gating on token 7 is cleanly isolated
        let last_tok_rows = &all_rows[all_rows.len() - heads_per_tok..];
        let delta: Vec<f32> = (0..head_width)
            .map(|i| if i % 2 == 0 { 2.0 } else { -2.0 })
            .collect();

        // Contextual bank aligned WITH token 7's embedding (+last_emb) vs anti-aligned (-last_emb)
        // Both have identical bias=-4.0, so if contextual routing were bypassed (h_mean=None),
        // both would produce identical logits! With live hidden-state routing wired, aligned >> anti.
        let mut bank_aligned = MemoryBank::new(
            "ctx-bank",
            "tenant/alpha",
            head_width,
            RowQuant::Int8,
            MoDEGate::Contextual {
                router_key: last_emb,
                temperature: 0.05,
                bias: -4.0,
                gain: 1.0,
            },
        );
        for &r in last_tok_rows {
            bank_aligned.insert_row(r, &delta)?;
        }

        let mut bank_anti = MemoryBank::new(
            "ctx-bank",
            "tenant/beta",
            head_width,
            RowQuant::Int8,
            MoDEGate::Contextual {
                router_key: neg_emb,
                temperature: 0.05,
                bias: -4.0,
                gain: 1.0,
            },
        );
        for &r in last_tok_rows {
            bank_anti.insert_row(r, &delta)?;
        }

        // Same bank_id in distinct namespaces MUST coexist
        overlay.mount(bank_aligned)?;
        overlay.mount(bank_anti)?;
        assert_eq!(overlay.stats()?.mounted_banks, 2);

        let logits_alpha = run_scoped(&RequestMemoryScope::namespaces(["tenant/alpha"]), None)?;
        let logits_beta = run_scoped(&RequestMemoryScope::namespaces(["tenant/beta"]), None)?;
        let logits_unauth = run_scoped(&RequestMemoryScope::namespaces(["tenant/gamma"]), None)?;

        // 1. Unauthorized tenant receives BIT-EXACT base logits (zero leakage)
        assert_eq!(
            logits_unauth, base_logits,
            "unauthorized namespace must receive bit-exact immutable base logits"
        );

        // 2. Live contextual hidden-state routing differentiates aligned vs anti-aligned banks
        let max_diff = |a: &[f32], b: &[f32]| -> f32 {
            a.iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max)
        };
        let shift_alpha = max_diff(&logits_alpha, &base_logits);
        let shift_beta = max_diff(&logits_beta, &base_logits);
        assert!(
            shift_alpha > 5.0 * shift_beta && shift_alpha > 1e-3,
            "live contextual routing must strongly prefer aligned bank: shift_alpha={shift_alpha:e}, shift_beta={shift_beta:e}"
        );

        // 3. Pinned snapshot stays immune to concurrent rollback_to(0)!
        let pinned = overlay.snapshot()?;
        overlay.rollback_to(0)?;
        assert!(!overlay.is_active());
        let logits_pinned_after_rollback = run_scoped(
            &RequestMemoryScope::namespaces(["tenant/alpha"]),
            Some(pinned),
        )?;
        assert_eq!(
            logits_pinned_after_rollback, logits_alpha,
            "request-pinned snapshot must remain bit-exact after concurrent rollback"
        );
        Ok(())
    }

    #[test]
    fn sparse_memory_overlay_end_to_end_target_token_recall_and_control_preservation() -> Result<()>
    {
        use crate::memory::{MemoryBank, MoDEGate, RequestMemoryScope, RowQuant};
        let bytes = gguf(41)?;
        let m = model(&bytes)?;
        let overlay = m
            .memory_overlay()
            .expect("zen6 model has PLE memory overlay");
        let head_width = m.ple_head_width()?;
        let ple_fp = m.ple_hash_fingerprint()?;

        let cue_prompt = [2u32, 9, 4, 11];
        let ctrl_prompt = [1u32, 6, 3, 8];
        let cue_all = m.ple_hash_rows(&[], &cue_prompt)?;
        let ctrl_all = m.ple_hash_rows(&[], &ctrl_prompt)?;
        // In the small synthetic fixture table (~24 rows), keep cue rows disjoint from
        // `ctrl_prompt` (deduplicated) so control preservation is strictly testable.
        let mut cue_rows: Vec<u32> = Vec::new();
        for &r in &cue_all {
            if !ctrl_all.contains(&r) && !cue_rows.contains(&r) {
                cue_rows.push(r);
            }
        }
        assert!(
            !cue_rows.is_empty(),
            "cue prompt must have at least one PLE row disjoint from control prompt"
        );

        let eval_logits = |prompt: &[u32], scope: &RequestMemoryScope| -> Result<Vec<f32>> {
            m.cache.hybrid().reset();
            let ids = Tensor::from_vec(prompt.to_vec(), (1, prompt.len()), &Device::Cpu)?;
            let logits = m.forward_with_scope(
                &ids,
                &[Vec::new()],
                &[0],
                vec![(prompt.len() - 1, 1)],
                None,
                scope,
                None,
            )?;
            logits.to_dtype(DType::F32)?.flatten_all()?.to_vec1()
        };
        let argmax = |v: &[f32]| -> usize {
            v.iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i)
                .unwrap()
        };

        let base_cue = eval_logits(&cue_prompt, &RequestMemoryScope::all())?;
        let base_ctrl = eval_logits(&ctrl_prompt, &RequestMemoryScope::all())?;
        let base_tok = argmax(&base_cue);
        let target_tok = (base_tok + 1) % base_cue.len();
        assert_ne!(base_tok, target_tok);

        // Stage 1 (end-to-end target latent optimization through all 4 model layers):
        // Estimate gradient of margin `logit[target_tok] - max_other` w.r.t. each coordinate of
        // `cue_rows`'s per-row deltas via finite differences and take backtracking ascent steps.
        let n_params = cue_rows.len() * head_width;
        let mut params = vec![0.0f32; n_params];
        let margin = |logits: &[f32]| -> f32 {
            let best_other = logits
                .iter()
                .enumerate()
                .filter(|&(i, _)| i != target_tok)
                .map(|(_, &v)| v)
                .fold(f32::NEG_INFINITY, f32::max);
            logits[target_tok] - best_other
        };
        let build_bank = |p: &[f32]| -> Result<MemoryBank> {
            let mut b = MemoryBank::new(
                "e2e-recall-bank",
                "tenant/private",
                head_width,
                RowQuant::Int8,
                MoDEGate::Constant { gain: 1.0 },
            );
            b.provenance.ple_hash_fingerprint = Some(ple_fp.clone());
            for (idx, &r) in cue_rows.iter().enumerate() {
                b.insert_row(r, &p[idx * head_width..(idx + 1) * head_width])?;
            }
            Ok(b)
        };

        for _step in 0..16 {
            overlay.mount(build_bank(&params)?)?;
            let cur_logits = eval_logits(&cue_prompt, &RequestMemoryScope::all())?;
            if argmax(&cur_logits) == target_tok {
                break;
            }
            let cur_m = margin(&cur_logits);
            let mut grad = vec![0.0f32; n_params];
            let eps = 0.25f32;
            for j in 0..n_params {
                let mut p_try = params.clone();
                p_try[j] += eps;
                overlay.mount(build_bank(&p_try)?)?;
                let m_try = margin(&eval_logits(&cue_prompt, &RequestMemoryScope::all())?);
                grad[j] = (m_try - cur_m) / eps;
            }
            let gnorm = grad.iter().map(|v| v * v).sum::<f32>().sqrt();
            if gnorm <= 1e-6 {
                break;
            }
            let mut accepted = false;
            for &lr in &[2.0f32, 1.0, 0.5, 0.25, 0.1] {
                let mut cand = params.clone();
                for j in 0..n_params {
                    cand[j] += lr * grad[j] / gnorm;
                }
                overlay.mount(build_bank(&cand)?)?;
                let cand_logits = eval_logits(&cue_prompt, &RequestMemoryScope::all())?;
                if margin(&cand_logits) > cur_m {
                    params = cand;
                    accepted = true;
                    break;
                }
            }
            if !accepted {
                break;
            }
        }
        overlay.rollback_to(0)?;

        // Stage 2: Serialize solved Int8 bank to `.hmem`, reload + validate compatibility, and mount!
        let hmem_path = std::env::temp_dir().join("zen7_e2e_recall_test.hmem");
        build_bank(&params)?.save_hmem(&hmem_path)?;
        let reloaded = MemoryBank::load_hmem(&hmem_path)?;
        let _ = std::fs::remove_file(&hmem_path);
        reloaded.check_compatibility(head_width, Some(&ple_fp))?;
        overlay.mount(reloaded)?;

        let mounted_cue = eval_logits(
            &cue_prompt,
            &RequestMemoryScope::namespaces(["tenant/private"]),
        )?;
        let mounted_ctrl = eval_logits(
            &ctrl_prompt,
            &RequestMemoryScope::namespaces(["tenant/private"]),
        )?;
        let unauth_cue = eval_logits(
            &cue_prompt,
            &RequestMemoryScope::namespaces(["tenant/other"]),
        )?;

        // 1. Mounted `.hmem` bank flips generated argmax token to the programmed target token!
        assert_eq!(
            argmax(&mounted_cue),
            target_tok,
            "mounted .hmem bank must flip generated token from {base_tok} to {target_tok}"
        );
        // 2. Unrelated control prompt is BIT-EXACTLY preserved!
        assert_eq!(
            mounted_ctrl, base_ctrl,
            "unrelated control prompt must be bit-exact with mounted .hmem bank"
        );
        // 3. Unauthorized tenant receives BIT-EXACT base logits!
        assert_eq!(
            unauth_cue, base_cue,
            "unauthorized tenant must receive bit-exact base logits"
        );
        // 4. Rollback restores BIT-EXACT base logits!
        overlay.rollback_to(0)?;
        let restored_cue = eval_logits(&cue_prompt, &RequestMemoryScope::all())?;
        assert_eq!(restored_cue, base_cue);
        Ok(())
    }

    #[test]
    fn sparse_memory_overlay_normal_model_context_snapshot_and_scope_parity() -> Result<()> {
        use crate::memory::{MemoryBank, MoDEGate, RequestMemoryScope, RowQuant};
        use crate::pipeline::{
            text_models_inputs_processor::FlashParams, ModelForwardContext, NormalModel,
        };
        let bytes = gguf(53)?;
        let m = model(&bytes)?;
        let overlay = m.memory_overlay().expect("zen6 overlay");
        let hw = m.ple_head_width()?;

        let prompt = [2u32, 9, 4, 11];
        let rows = m.ple_hash_rows(&[], &prompt)?;
        let run_normal = |snap: Option<Arc<crate::memory::OverlaySnapshot>>,
                          scope: RequestMemoryScope|
         -> Result<Vec<f32>> {
            m.cache.hybrid().reset();
            let ids = Tensor::from_vec(prompt.to_vec(), (1, prompt.len()), &Device::Cpu)?;
            let offsets = [0usize];
            let ctx_lens = [(prompt.len() - 1, 1)];
            let pos_ids = [prompt.len()];
            let flash = FlashParams::empty(false);
            let prior = vec![Vec::new()];
            let snaps = [snap];
            let scopes = [scope];
            let mut ctx = ModelForwardContext::new(&offsets, &ctx_lens, &pos_ids, None, &flash)
                .with_prior(&prior)
                .with_memory(&snaps, &scopes);
            let logits = NormalModel::forward(&m, &ids, &mut ctx)?;
            logits.to_dtype(DType::F32)?.flatten_all()?.to_vec1()
        };

        let base = run_normal(None, RequestMemoryScope::all())?;

        let mut bank = MemoryBank::new(
            "nvfp4-bank",
            "tenant/nvfp4",
            hw,
            RowQuant::Int8,
            MoDEGate::Constant { gain: 1.0 },
        );
        for &r in &rows {
            bank.insert_row(r, &vec![0.6f32; hw])?;
        }
        overlay.mount(bank)?;

        let snap = NormalModel::memory_overlay_snapshot(&m)?
            .expect("NormalModel must expose active overlay snapshot");
        assert_eq!(snap.rev, 1);
        assert!(snap
            .cache_salt_tag(&RequestMemoryScope::namespaces(["tenant/nvfp4"]))
            .is_some());
        assert!(snap
            .cache_salt_tag(&RequestMemoryScope::namespaces(["tenant/other"]))
            .is_none());

        let auth = run_normal(
            Some(Arc::clone(&snap)),
            RequestMemoryScope::namespaces(["tenant/nvfp4"]),
        )?;
        let unauth = run_normal(
            Some(Arc::clone(&snap)),
            RequestMemoryScope::namespaces(["tenant/other"]),
        )?;
        assert_ne!(auth, base, "authorized NormalModel request must see bank");
        assert_eq!(
            unauth, base,
            "unauthorized NormalModel request must receive bit-exact base logits"
        );

        // Concurrent rollback_to(0) must not alter an in-flight request's pinned snapshot!
        overlay.rollback_to(0)?;
        let pinned_after_rollback =
            run_normal(Some(snap), RequestMemoryScope::namespaces(["tenant/nvfp4"]))?;
        assert_eq!(pinned_after_rollback, auth);
        Ok(())
    }

    #[test]
    fn sparse_memory_overlay_pinned_empty_snapshot_ignores_later_mounts() -> Result<()> {
        use crate::memory::{
            LowRankWeightDelta, MemoryBank, MoDEGate, RequestMemoryScope, RowQuant,
        };
        let bytes = gguf(61)?;
        let m = model(&bytes)?;
        let overlay = m.memory_overlay().expect("zen7 overlay");
        let hw = m.ple_head_width()?;
        let num_heads = m.ple_num_heads()?;
        let hidden = m.tok_embeddings.hidden_size();
        let e_dim = hw * num_heads;

        let prompt = [3u32, 7, 12, 5];
        let rows = m.ple_hash_rows(&[], &prompt)?;
        let ids = Tensor::from_vec(prompt.to_vec(), (1, prompt.len()), &Device::Cpu)?;

        // Capture baseline logits AND pin the rev-0 empty snapshot BEFORE any bank is mounted.
        let snap_empty = m
            .memory_overlay_snapshot()?
            .expect("model exposes rev-0 empty snapshot");
        assert_eq!(snap_empty.rev, 0);
        assert!(!snap_empty.is_active());

        m.reset_single_slot_cache()?;
        let base_logits: Vec<f32> = m
            .forward_with_scope(
                &ids,
                &[Vec::new()],
                &[0],
                vec![(prompt.len() - 1, 1)],
                None,
                &RequestMemoryScope::all(),
                Some(Arc::clone(&snap_empty)),
            )?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1()?;
        let base_ngram: Vec<f32> = m
            .embed_ngram_with_snapshot(
                &[Vec::new()],
                &ids,
                Some(&snap_empty),
                &RequestMemoryScope::all(),
            )?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1()?;

        // Now mount an active coupled bank (BOTH sparse rows AND low-rank value_proj_delta!).
        let mut bank = MemoryBank::new(
            "later-bank",
            "public",
            hw,
            RowQuant::F32,
            MoDEGate::Constant { gain: 1.0 },
        );
        for &r in &rows {
            bank.insert_row(r, &vec![0.75f32; hw])?;
        }
        bank.value_proj_delta = Some(LowRankWeightDelta {
            d_out: hidden,
            d_in: e_dim,
            rank: 2,
            u: vec![0.25f32; hidden * 2],
            v: vec![0.15f32; e_dim * 2],
        });
        overlay.mount(bank)?;

        // Sanity: a new request (pinned to rev 1) sees the newly mounted bank.
        let snap_r1 = m.memory_overlay_snapshot()?.expect("rev 1");
        m.reset_single_slot_cache()?;
        let active_logits: Vec<f32> = m
            .forward_with_scope(
                &ids,
                &[Vec::new()],
                &[0],
                vec![(prompt.len() - 1, 1)],
                None,
                &RequestMemoryScope::all(),
                Some(snap_r1),
            )?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1()?;
        assert_ne!(active_logits, base_logits);

        // Defect #1 check: the request pinned to `snap_empty` (rev 0) MUST stay bit-exact with
        // baseline on BOTH `forward_with_scope` AND `embed_ngram_with_snapshot` (never falling
        // through to the newly mounted live overlay!).
        m.reset_single_slot_cache()?;
        let pinned_empty_logits: Vec<f32> = m
            .forward_with_scope(
                &ids,
                &[Vec::new()],
                &[0],
                vec![(prompt.len() - 1, 1)],
                None,
                &RequestMemoryScope::all(),
                Some(Arc::clone(&snap_empty)),
            )?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1()?;
        let pinned_empty_ngram: Vec<f32> = m
            .embed_ngram_with_snapshot(
                &[Vec::new()],
                &ids,
                Some(&snap_empty),
                &RequestMemoryScope::all(),
            )?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1()?;
        assert_eq!(
            pinned_empty_logits, base_logits,
            "explicitly pinned empty snapshot must ignore later mounted rows & low-rank deltas"
        );
        assert_eq!(
            pinned_empty_ngram, base_ngram,
            "embed_ngram_with_snapshot with pinned empty snapshot must ignore later mounts"
        );
        Ok(())
    }

    #[test]
    fn sparse_memory_overlay_mixed_batch_per_sequence_snapshot_and_scope_isolation() -> Result<()> {
        use crate::memory::{
            LowRankWeightDelta, MemoryBank, MoDEGate, RequestMemoryScope, RowQuant,
        };
        let bytes = gguf(67)?;
        let m = model(&bytes)?;
        let overlay = m.memory_overlay().expect("zen7 overlay");
        let hw = m.ple_head_width()?;
        let num_heads = m.ple_num_heads()?;
        let hidden = m.tok_embeddings.hidden_size();
        let e_dim = hw * num_heads;

        let p0 = [2u32, 5, 9, 13];
        let p1 = [4u32, 8, 11, 14];
        let rows0 = m.ple_hash_rows(&[], &p0)?;
        let rows1 = m.ple_hash_rows(&[], &p1)?;

        let snap_empty = m.memory_overlay_snapshot()?.expect("rev 0");

        // Mount bank_a in tenant/alpha (rev 1) with sparse rows + low-rank delta.
        let mut bank_a = MemoryBank::new(
            "bank_a",
            "tenant/alpha",
            hw,
            RowQuant::F32,
            MoDEGate::Constant { gain: 1.0 },
        );
        for &r in rows0.iter().chain(&rows1) {
            bank_a.insert_row(r, &vec![0.5f32; hw])?;
        }
        bank_a.value_proj_delta = Some(LowRankWeightDelta {
            d_out: hidden,
            d_in: e_dim,
            rank: 1,
            u: vec![0.2f32; hidden],
            v: vec![0.1f32; e_dim],
        });
        overlay.mount(bank_a)?;

        // Mount bank_b in tenant/beta (rev 2) with opposite sign rows + low-rank delta.
        let mut bank_b = MemoryBank::new(
            "bank_b",
            "tenant/beta",
            hw,
            RowQuant::F32,
            MoDEGate::Constant { gain: 1.0 },
        );
        for &r in rows0.iter().chain(&rows1) {
            bank_b.insert_row(r, &vec![-0.7f32; hw])?;
        }
        bank_b.value_proj_delta = Some(LowRankWeightDelta {
            d_out: hidden,
            d_in: e_dim,
            rank: 1,
            u: vec![-0.3f32; hidden],
            v: vec![0.15f32; e_dim],
        });
        overlay.mount(bank_b)?;
        let snap_r2 = m.memory_overlay_snapshot()?.expect("rev 2");

        // Helper: run a single sequence isolated in its own slot.
        let run_single = |prompt: &[u32],
                          snap: Arc<crate::memory::OverlaySnapshot>,
                          scope: RequestMemoryScope|
         -> Result<Vec<f32>> {
            m.reset_single_slot_cache()?;
            let ids = Tensor::from_vec(prompt.to_vec(), (1, prompt.len()), &Device::Cpu)?;
            m.forward_with_scope(
                &ids,
                &[Vec::new()],
                &[0],
                vec![(prompt.len() - 1, 1)],
                None,
                &scope,
                Some(snap),
            )?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1()
        };

        let ref_p0_alpha = run_single(
            &p0,
            Arc::clone(&snap_r2),
            RequestMemoryScope::namespaces(["tenant/alpha"]),
        )?;
        let ref_p1_beta = run_single(
            &p1,
            Arc::clone(&snap_r2),
            RequestMemoryScope::namespaces(["tenant/beta"]),
        )?;
        let ref_p1_alpha = run_single(
            &p1,
            Arc::clone(&snap_r2),
            RequestMemoryScope::namespaces(["tenant/alpha"]),
        )?;
        let ref_p0_empty = run_single(&p0, Arc::clone(&snap_empty), RequestMemoryScope::all())?;
        assert_ne!(ref_p1_beta, ref_p1_alpha);
        assert_ne!(ref_p0_alpha, ref_p0_empty);

        // Helper: run a batch of 2 sequences with per-sequence snapshots and scopes.
        let run_batch2 = |snaps: [Option<Arc<crate::memory::OverlaySnapshot>>; 2],
                          scopes: [RequestMemoryScope; 2]|
         -> Result<(Vec<f32>, Vec<f32>)> {
            {
                let mut cache = m.cache.hybrid();
                cache.reset();
                let s0 = cache.allocate_seq().expect("slot 0") as u32;
                let s1 = cache.allocate_seq().expect("slot 1") as u32;
                cache.set_state_indices(Some(Tensor::new(&[s0, s1], &Device::Cpu)?));
                cache.set_state_indices_host(Some(vec![s0, s1]));
            }
            let mut flat = Vec::with_capacity(p0.len() + p1.len());
            flat.extend_from_slice(&p0);
            flat.extend_from_slice(&p1);
            let ids = Tensor::from_vec(flat, (2, p0.len()), &Device::Cpu)?;
            let logits = m
                .forward_with_batch_memory(
                    &ids,
                    &[Vec::new(), Vec::new()],
                    &[0, 0],
                    vec![(p0.len() - 1, 1), (p1.len() - 1, 1)],
                    None,
                    &scopes,
                    &snaps,
                    &[],
                )?
                .to_dtype(DType::F32)?;
            let l0: Vec<f32> = logits.narrow(0, 0, 1)?.flatten_all()?.to_vec1()?;
            let l1: Vec<f32> = logits.narrow(0, 1, 1)?.flatten_all()?.to_vec1()?;
            Ok((l0, l1))
        };

        let max_diff = |a: &[f32], b: &[f32]| -> f32 {
            a.iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max)
        };

        // Case 1: Mixed-tenant batch (Seq 0 = tenant/alpha, Seq 1 = tenant/beta).
        let (b1_l0, b1_l1) = run_batch2(
            [Some(Arc::clone(&snap_r2)), Some(Arc::clone(&snap_r2))],
            [
                RequestMemoryScope::namespaces(["tenant/alpha"]),
                RequestMemoryScope::namespaces(["tenant/beta"]),
            ],
        )?;
        assert!(
            max_diff(&b1_l0, &ref_p0_alpha) < 1e-4,
            "Seq 0 in mixed-tenant batch diverged from isolated tenant/alpha: {}",
            max_diff(&b1_l0, &ref_p0_alpha)
        );
        assert!(
            max_diff(&b1_l1, &ref_p1_beta) < 1e-4,
            "Seq 1 in mixed-tenant batch diverged from isolated tenant/beta: {}",
            max_diff(&b1_l1, &ref_p1_beta)
        );
        assert!(
            max_diff(&b1_l1, &ref_p1_alpha) > 1e-3,
            "Seq 1 must NOT collapse onto Seq 0's tenant/alpha scope!"
        );

        // Case 2: Mixed-revision batch (Seq 0 = pinned empty rev 0, Seq 1 = rev 2 tenant/beta).
        let (b2_l0, b2_l1) = run_batch2(
            [Some(Arc::clone(&snap_empty)), Some(Arc::clone(&snap_r2))],
            [
                RequestMemoryScope::all(),
                RequestMemoryScope::namespaces(["tenant/beta"]),
            ],
        )?;
        assert!(
            max_diff(&b2_l0, &ref_p0_empty) < 1e-4,
            "Seq 0 pinned empty in mixed-rev batch diverged from baseline: {}",
            max_diff(&b2_l0, &ref_p0_empty)
        );
        assert!(
            max_diff(&b2_l1, &ref_p1_beta) < 1e-4,
            "Seq 1 active in mixed-rev batch diverged from isolated tenant/beta: {}",
            max_diff(&b2_l1, &ref_p1_beta)
        );
        Ok(())
    }

    #[test]
    fn switch_linear_adapters_route_per_request_over_shared_base_and_mixed_batches() -> Result<()> {
        use crate::models::zen7_adapters::SwitchLinearAdapterSpec;
        use crate::pipeline::{
            text_models_inputs_processor::FlashParams, ModelForwardContext, NormalModel,
        };

        let bytes = gguf(73)?;
        let mut m = model(&bytes)?;
        let tmp = tempfile::tempdir().map_err(hanzo_ml::Error::msg)?;

        let write_adapter = |sku: &str,
                             rank: usize,
                             scale: f32,
                             seed: usize|
         -> Result<std::path::PathBuf> {
            let dir = tmp.path().join(sku);
            std::fs::create_dir_all(&dir).map_err(hanzo_ml::Error::msg)?;
            std::fs::write(
                dir.join("adapter_config.json"),
                serde_json::json!({
                    "num_layers": 2,
                    "lora_parameters": {"rank": rank, "scale": scale}
                })
                .to_string(),
            )
            .map_err(hanzo_ml::Error::msg)?;
            let mut tensors: HashMap<String, Tensor> = HashMap::new();
            for layer in 2..=3usize {
                for (proj, in_dim, out_dim) in [
                    ("gate_proj", HIDDEN, FFN),
                    ("up_proj", HIDDEN, FFN),
                    ("down_proj", FFN, HIDDEN),
                ] {
                    // MLX SwitchLinear layout: lora_a [E, in_dim, rank], lora_b [E, rank, out_dim]
                    let a_vals: Vec<f32> = (0..(EXPERTS * in_dim * rank))
                        .map(|i| (((i * 7 + layer * 13 + seed) % 19) as f32 - 9.0) * 0.08)
                        .collect();
                    let b_vals: Vec<f32> = (0..(EXPERTS * rank * out_dim))
                        .map(|i| (((i * 11 + layer * 17 + seed) % 23) as f32 - 11.0) * 0.08)
                        .collect();
                    let a = Tensor::from_vec(a_vals, (EXPERTS, in_dim, rank), &Device::Cpu)?
                        .to_dtype(DType::BF16)?;
                    let b = Tensor::from_vec(b_vals, (EXPERTS, rank, out_dim), &Device::Cpu)?
                        .to_dtype(DType::BF16)?;
                    tensors.insert(
                        format!("language_model.model.layers.{layer}.mlp.switch_mlp.{proj}.lora_a"),
                        a,
                    );
                    tensors.insert(
                        format!("language_model.model.layers.{layer}.mlp.switch_mlp.{proj}.lora_b"),
                        b,
                    );
                }
            }
            let st_path = dir.join("adapters.safetensors");
            hanzo_ml::safetensors::save(&tensors, &st_path)?;
            Ok(dir)
        };

        let p0 = [2u32, 9, 4, 11];
        let p1 = [5u32, 1, 13, 6];

        let run_single =
            |m: &ModelWeights, prompt: &[u32], sku: Option<&str>| -> Result<Vec<f32>> {
                m.cache.hybrid().reset();
                let ids = Tensor::from_vec(prompt.to_vec(), (1, prompt.len()), &Device::Cpu)?;
                let offsets = [0usize];
                let ctx_lens = [(prompt.len() - 1, 1)];
                let pos_ids = [prompt.len()];
                let flash = FlashParams::empty(false);
                let prior = vec![Vec::new()];
                let adapters = [sku.map(str::to_string)];
                let mut ctx = ModelForwardContext::new(&offsets, &ctx_lens, &pos_ids, None, &flash)
                    .with_prior(&prior)
                    .with_adapter_skus(&adapters);
                let logits = NormalModel::forward(m, &ids, &mut ctx)?;
                logits.to_dtype(DType::F32)?.flatten_all()?.to_vec1()
            };

        // Baseline BEFORE attaching any adapters.
        let baseline_p0 = run_single(&m, &p0, None)?;
        let baseline_p1 = run_single(&m, &p1, None)?;

        // Register both coder (rank=4) and cyber (rank=2) onto the SAME shared base ModelWeights.
        let coder_dir = write_adapter("zen7-coder", 4, 2.0, 1)?;
        let cyber_dir = write_adapter("zen7-cyber", 2, 2.0, 97)?;
        let coder_spec = SwitchLinearAdapterSpec::from_path("zen7-coder", &coder_dir)
            .map_err(hanzo_ml::Error::msg)?;
        let cyber_spec = SwitchLinearAdapterSpec::from_path("zen7-cyber", &cyber_dir)
            .map_err(hanzo_ml::Error::msg)?;
        m.register_switch_linear_adapter(coder_spec)
            .map_err(hanzo_ml::Error::msg)?;
        m.register_switch_linear_adapter(cyber_spec)
            .map_err(hanzo_ml::Error::msg)?;
        assert!(m.has_switch_linear_adapter("zen7-coder"));
        assert!(m.has_switch_linear_adapter("zenlm/zen7-coder"));
        assert!(m.has_switch_linear_adapter("zen7-cyber"));
        assert!(!m.has_switch_linear_adapter("zen7"));

        let max_diff = |a: &[f32], b: &[f32]| -> f32 {
            a.iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max)
        };

        // Base requests (`None` and `"zen7"`) remain bit-exact with pre-adapter baseline.
        assert_eq!(run_single(&m, &p0, None)?, baseline_p0);
        assert_eq!(run_single(&m, &p0, Some("zen7"))?, baseline_p0);

        // Adapted requests diverge from base AND from each other.
        let coder_p0 = run_single(&m, &p0, Some("zen7-coder"))?;
        let coder_p1 = run_single(&m, &p1, Some("zen7-coder"))?;
        let cyber_p0 = run_single(&m, &p0, Some("zen7-cyber"))?;
        assert!(
            max_diff(&coder_p0, &baseline_p0) > 1e-3,
            "zen7-coder must alter MoE outputs over base"
        );
        assert!(
            max_diff(&cyber_p0, &baseline_p0) > 1e-3,
            "zen7-cyber must alter MoE outputs over base"
        );
        assert!(
            max_diff(&coder_p0, &cyber_p0) > 1e-3,
            "zen7-coder and zen7-cyber must route distinct adapter weights"
        );

        // Mixed batch [None (base zen7), Some("zen7-coder")] on the SAME forward pass!
        {
            let mut cache = m.cache.hybrid();
            cache.reset();
            let s0 = cache.allocate_seq().expect("slot 0") as u32;
            let s1 = cache.allocate_seq().expect("slot 1") as u32;
            cache.set_state_indices(Some(Tensor::new(&[s0, s1], &Device::Cpu)?));
            cache.set_state_indices_host(Some(vec![s0, s1]));
        }
        let mut flat = Vec::with_capacity(p0.len() + p1.len());
        flat.extend_from_slice(&p0);
        flat.extend_from_slice(&p1);
        let ids = Tensor::from_vec(flat, (2, p0.len()), &Device::Cpu)?;
        let offsets = [0usize, 0];
        let ctx_lens = [(p0.len() - 1, 1), (p1.len() - 1, 1)];
        let pos_ids = [p0.len(), p1.len()];
        let flash = FlashParams::empty(false);
        let prior = vec![Vec::new(), Vec::new()];
        let adapters = [None, Some("zen7-coder".to_string())];
        let mut ctx = ModelForwardContext::new(&offsets, &ctx_lens, &pos_ids, None, &flash)
            .with_prior(&prior)
            .with_adapter_skus(&adapters);
        let batch_logits = NormalModel::forward(&m, &ids, &mut ctx)?.to_dtype(DType::F32)?;
        let row0: Vec<f32> = batch_logits.narrow(0, 0, 1)?.flatten_all()?.to_vec1()?;
        let row1: Vec<f32> = batch_logits.narrow(0, 1, 1)?.flatten_all()?.to_vec1()?;
        assert!(
            max_diff(&row0, &baseline_p0) < 1e-4,
            "mixed batch row 0 (base) diverged from baseline: {}",
            max_diff(&row0, &baseline_p0)
        );
        assert!(
            max_diff(&row1, &coder_p1) < 1e-4,
            "mixed batch row 1 (zen7-coder) diverged from isolated coder: {}",
            max_diff(&row1, &coder_p1)
        );
        assert!(
            max_diff(&row1, &baseline_p1) > 1e-3,
            "mixed batch row 1 must not collapse to base logits"
        );
        Ok(())
    }

    #[test]
    fn compressed_delta_live_mixed_batch_isolation_composition_and_unmount() -> Result<()> {
        use crate::models::zen7_adapters::{
            is_compressed_delta_adapter_path, CompressedDeltaSpec, SwitchLinearAdapterSpec,
        };
        use crate::pipeline::{
            text_models_inputs_processor::FlashParams, ModelForwardContext, NormalModel,
        };

        let bytes = gguf(91)?;
        let mut m = model(&bytes)?;
        let tmp = tempfile::tempdir().map_err(hanzo_ml::Error::msg)?;

        // Serialize a real compact BF16 + CSR CompressedDeltaBundle .safetensors covering ALL 8
        // Zen 7 dense projection targets across GDN (layer 2) and FullAttention (layer 3).
        let delta_path = tmp.path().join("zen7_nullspace_compact.safetensors");
        {
            use ::safetensors::tensor::{Dtype as StDtype, TensorView};
            use half::bf16;
            let specs: &[(&str, usize, usize, usize, usize)] = &[
                (
                    "model.layers.2.linear_attn.out_proj.delta",
                    HIDDEN,
                    GDN_V_HEADS * GDN_DIM,
                    2,
                    11,
                ),
                (
                    "model.layers.2.mlp.shared_expert.gate_proj.delta",
                    FFN,
                    HIDDEN,
                    2,
                    13,
                ),
                (
                    "model.layers.2.mlp.shared_expert.up_proj.delta",
                    FFN,
                    HIDDEN,
                    2,
                    17,
                ),
                (
                    "model.layers.2.mlp.shared_expert.down_proj.delta",
                    HIDDEN,
                    FFN,
                    2,
                    19,
                ),
                (
                    "model.layers.3.self_attn.q_proj.delta",
                    2 * HEADS * HEAD_DIM,
                    HIDDEN,
                    2,
                    23,
                ),
                (
                    "model.layers.3.self_attn.k_proj.delta",
                    HEAD_DIM,
                    HIDDEN,
                    2,
                    29,
                ),
                (
                    "model.layers.3.self_attn.v_proj.delta",
                    HEAD_DIM,
                    HIDDEN,
                    2,
                    31,
                ),
                (
                    "model.layers.3.self_attn.o_proj.delta",
                    HIDDEN,
                    HEADS * HEAD_DIM,
                    2,
                    37,
                ),
                (
                    "model.layers.3.mlp.shared_expert.down_proj.delta",
                    HIDDEN,
                    FFN,
                    2,
                    41,
                ),
            ];
            let mut owned: Vec<(String, StDtype, Vec<usize>, Vec<u8>)> = Vec::new();
            let bf16_bytes = |vals: &[f32]| -> Vec<u8> {
                let mut out = Vec::with_capacity(vals.len() * 2);
                for &v in vals {
                    out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
                }
                out
            };
            for &(name, n_out, k_in, r, seed) in specs {
                let u_vals: Vec<f32> = (0..n_out * r)
                    .map(|i| (((i * 7 + seed) % 19) as f32 - 9.0) * 0.05)
                    .collect();
                let v_vals: Vec<f32> = (0..r * k_in)
                    .map(|i| (((i * 11 + seed) % 23) as f32 - 11.0) * 0.05)
                    .collect();
                owned.push((
                    format!("{name}.u.data"),
                    StDtype::BF16,
                    vec![n_out, r],
                    bf16_bytes(&u_vals),
                ));
                owned.push((
                    format!("{name}.v.data"),
                    StDtype::BF16,
                    vec![r, k_in],
                    bf16_bytes(&v_vals),
                ));
                let mut rp_bytes = Vec::with_capacity((n_out + 1) * 4);
                rp_bytes.extend_from_slice(&0i32.to_le_bytes());
                for _ in 1..n_out {
                    rp_bytes.extend_from_slice(&1i32.to_le_bytes());
                }
                rp_bytes.extend_from_slice(&2i32.to_le_bytes());
                owned.push((
                    format!("{name}.s.row_ptr"),
                    StDtype::I32,
                    vec![n_out + 1],
                    rp_bytes,
                ));
                let mut cd_bytes = Vec::with_capacity(4);
                cd_bytes.extend_from_slice(&0u16.to_le_bytes());
                cd_bytes.extend_from_slice(&((k_in - 1) as u16).to_le_bytes());
                owned.push((
                    format!("{name}.s.col_delta"),
                    StDtype::U16,
                    vec![2],
                    cd_bytes,
                ));
                owned.push((
                    format!("{name}.s.vals"),
                    StDtype::BF16,
                    vec![2],
                    bf16_bytes(&[0.125, -0.25]),
                ));
            }
            let views: Vec<(&str, TensorView<'_>)> = owned
                .iter()
                .map(|(k, dt, sh, data)| {
                    (
                        k.as_str(),
                        TensorView::new(*dt, sh.clone(), data).expect("view"),
                    )
                })
                .collect();
            let serialized = ::safetensors::serialize(views, None).map_err(hanzo_ml::Error::msg)?;
            std::fs::write(&delta_path, serialized).map_err(hanzo_ml::Error::msg)?;
        }
        assert!(is_compressed_delta_adapter_path(&delta_path));

        // Also create a SwitchLinear adapter on layers 2..=3 for composition testing.
        let sw_dir = tmp.path().join("zen7-composed-sw");
        std::fs::create_dir_all(&sw_dir).map_err(hanzo_ml::Error::msg)?;
        std::fs::write(
            sw_dir.join("adapter_config.json"),
            serde_json::json!({"num_layers": 2, "lora_parameters": {"rank": 2, "scale": 2.0}})
                .to_string(),
        )
        .map_err(hanzo_ml::Error::msg)?;
        {
            let mut tensors: HashMap<String, Tensor> = HashMap::new();
            for layer in 2..=3usize {
                for (proj, in_dim, out_dim) in [
                    ("gate_proj", HIDDEN, FFN),
                    ("up_proj", HIDDEN, FFN),
                    ("down_proj", FFN, HIDDEN),
                ] {
                    let a_vals: Vec<f32> = (0..(EXPERTS * in_dim * 2))
                        .map(|i| (((i * 5 + layer * 13) % 17) as f32 - 8.0) * 0.06)
                        .collect();
                    let b_vals: Vec<f32> = (0..(EXPERTS * 2 * out_dim))
                        .map(|i| (((i * 9 + layer * 19) % 21) as f32 - 10.0) * 0.06)
                        .collect();
                    tensors.insert(
                        format!("language_model.model.layers.{layer}.mlp.switch_mlp.{proj}.lora_a"),
                        Tensor::from_vec(a_vals, (EXPERTS, in_dim, 2), &Device::Cpu)?
                            .to_dtype(DType::BF16)?,
                    );
                    tensors.insert(
                        format!("language_model.model.layers.{layer}.mlp.switch_mlp.{proj}.lora_b"),
                        Tensor::from_vec(b_vals, (EXPERTS, 2, out_dim), &Device::Cpu)?
                            .to_dtype(DType::BF16)?,
                    );
                }
            }
            hanzo_ml::safetensors::save(&tensors, sw_dir.join("adapters.safetensors"))?;
        }

        let p0 = [3u32, 7, 2, 12];
        let p1 = [6u32, 1, 14, 5];
        let p2 = [4u32, 10, 3, 8];

        let run_single =
            |m: &ModelWeights, prompt: &[u32], sku: Option<&str>| -> Result<Vec<f32>> {
                m.cache.hybrid().reset();
                let ids = Tensor::from_vec(prompt.to_vec(), (1, prompt.len()), &Device::Cpu)?;
                let offsets = [0usize];
                let ctx_lens = [(prompt.len() - 1, 1)];
                let pos_ids = [prompt.len()];
                let flash = FlashParams::empty(false);
                let prior = vec![Vec::new()];
                let adapters = [sku.map(str::to_string)];
                let mut ctx = ModelForwardContext::new(&offsets, &ctx_lens, &pos_ids, None, &flash)
                    .with_prior(&prior)
                    .with_adapter_skus(&adapters);
                let logits = NormalModel::forward(m, &ids, &mut ctx)?;
                logits.to_dtype(DType::F32)?.flatten_all()?.to_vec1()
            };

        let max_diff = |a: &[f32], b: &[f32]| -> f32 {
            a.iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max)
        };

        let base_p0 = run_single(&m, &p0, None)?;
        let base_p1 = run_single(&m, &p1, None)?;
        let base_p2 = run_single(&m, &p2, None)?;

        // Register CompressedDeltaBundle under "zen7-nullspace" AND composed with SwitchLinear
        // under "zen7-composed".
        let delta_spec = CompressedDeltaSpec::from_path("zen7-nullspace", &delta_path)
            .map_err(hanzo_ml::Error::msg)?;
        let expected_tag = delta_spec.cache_salt_tag();
        assert!(expected_tag.starts_with("delta_bundle:"));
        assert_eq!(expected_tag.len(), "delta_bundle:".len() + 64);
        m.register_compressed_delta_bundle(delta_spec)
            .map_err(hanzo_ml::Error::msg)?;

        let composed_delta = CompressedDeltaSpec::from_path("zen7-composed", &delta_path)
            .map_err(hanzo_ml::Error::msg)?;
        let composed_sw = SwitchLinearAdapterSpec::from_path("zen7-composed", &sw_dir)
            .map_err(hanzo_ml::Error::msg)?;
        m.register_compressed_delta_bundle(composed_delta)
            .map_err(hanzo_ml::Error::msg)?;
        m.register_switch_linear_adapter(composed_sw)
            .map_err(hanzo_ml::Error::msg)?;

        assert!(m.has_compressed_delta_bundle("zen7-nullspace"));
        assert!(!m.has_compressed_delta_bundle("zen7"));
        assert_eq!(
            m.compressed_delta_cache_tag(Some("zen7-nullspace"))
                .as_deref(),
            Some(expected_tag.as_str())
        );
        assert_eq!(m.compressed_delta_cache_tag(None), None);

        // Base stays bit-exact; delta and composed diverge cleanly.
        assert_eq!(run_single(&m, &p0, None)?, base_p0);
        assert_eq!(run_single(&m, &p0, Some("zen7"))?, base_p0);
        let delta_p1 = run_single(&m, &p1, Some("zen7-nullspace"))?;
        let composed_p2 = run_single(&m, &p2, Some("zen7-composed"))?;
        let delta_p2 = run_single(&m, &p2, Some("zen7-nullspace"))?;
        assert!(
            max_diff(&delta_p1, &base_p1) > 1e-3,
            "CompressedDeltaBundle must alter Zen 7 logits"
        );
        assert!(
            max_diff(&composed_p2, &delta_p2) > 1e-3,
            "Composed SwitchLinear + CompressedDeltaBundle must differ from delta-only"
        );
        assert!(
            max_diff(&composed_p2, &base_p2) > 1e-3,
            "Composed SKU must differ from base"
        );
        assert!(m.compressed_delta_resident_bytes() > 0);

        // Mixed 3-row batch: [None (base), Some("zen7-nullspace"), Some("zen7-composed")].
        {
            let mut cache = m.cache.hybrid();
            cache.reset();
            let s0 = cache.allocate_seq().expect("slot 0") as u32;
            let s1 = cache.allocate_seq().expect("slot 1") as u32;
            let s2 = cache.allocate_seq().expect("slot 2") as u32;
            cache.set_state_indices(Some(Tensor::new(&[s0, s1, s2], &Device::Cpu)?));
            cache.set_state_indices_host(Some(vec![s0, s1, s2]));
        }
        let mut flat = Vec::with_capacity(p0.len() * 3);
        flat.extend_from_slice(&p0);
        flat.extend_from_slice(&p1);
        flat.extend_from_slice(&p2);
        let ids = Tensor::from_vec(flat, (3, p0.len()), &Device::Cpu)?;
        let offsets = [0usize, 0, 0];
        let ctx_lens = [(p0.len() - 1, 1), (p1.len() - 1, 1), (p2.len() - 1, 1)];
        let pos_ids = [p0.len(), p1.len(), p2.len()];
        let flash = FlashParams::empty(false);
        let prior = vec![Vec::new(), Vec::new(), Vec::new()];
        let adapters = [
            None,
            Some("zen7-nullspace".to_string()),
            Some("zen7-composed".to_string()),
        ];
        let mut ctx = ModelForwardContext::new(&offsets, &ctx_lens, &pos_ids, None, &flash)
            .with_prior(&prior)
            .with_adapter_skus(&adapters);
        let batch_logits = NormalModel::forward(&m, &ids, &mut ctx)?.to_dtype(DType::F32)?;
        let r0: Vec<f32> = batch_logits.narrow(0, 0, 1)?.flatten_all()?.to_vec1()?;
        let r1: Vec<f32> = batch_logits.narrow(0, 1, 1)?.flatten_all()?.to_vec1()?;
        let r2: Vec<f32> = batch_logits.narrow(0, 2, 1)?.flatten_all()?.to_vec1()?;
        assert!(
            max_diff(&r0, &base_p0) < 1e-4,
            "mixed batch row 0 (base) leaked: {}",
            max_diff(&r0, &base_p0)
        );
        assert!(
            max_diff(&r1, &delta_p1) < 1e-4,
            "mixed batch row 1 (zen7-nullspace) mismatch: {}",
            max_diff(&r1, &delta_p1)
        );
        assert!(
            max_diff(&r2, &composed_p2) < 1e-4,
            "mixed batch row 2 (zen7-composed) mismatch: {}",
            max_diff(&r2, &composed_p2)
        );

        // Unmount "zen7-nullspace" and verify bit-exact rollback to base logits + cache salt cleared.
        assert!(m.unmount_compressed_delta_bundle("zen7-nullspace"));
        assert!(!m.has_compressed_delta_bundle("zen7-nullspace"));
        assert_eq!(m.compressed_delta_cache_tag(Some("zen7-nullspace")), None);
        assert_eq!(run_single(&m, &p1, Some("zen7-nullspace"))?, base_p1);
        Ok(())
    }

    /// Exact AdamW optimizer-state save/resume parity: training 3 steps -> checkpoint -> fresh
    /// Trainer -> resume -> 3 more steps matches 6 uninterrupted steps within `< 1e-6`.
    #[test]
    fn checkpoint_resume_matches_uninterrupted_training() -> Result<()> {
        use crate::models::zen7_lora::Training;
        use crate::models::zen7_train::Trainer;

        let dev = Device::Cpu;
        let batch = examples();

        // Run A: 6 uninterrupted steps
        let train_a = Training::new(
            lora_spec(1..=2),
            tiny_config().text().num_experts,
            dev.clone(),
        );
        let (model_a, _, _dir_a) = train_a.load(|| tiny_model(&dev, DType::F32))?;
        let adapter_a = train_a.adapter();
        seed_adapter(&adapter_a, &dev)?;
        let init_vals = flat(&adapter_a.params())?;
        let mut trainer_a = Trainer::new(&model_a, adapter_a.clone(), train_config(10))?;
        let mut losses_a = Vec::new();
        for _ in 0..6 {
            losses_a.push(trainer_a.train_step(&batch)?.loss);
        }
        let final_a = flat(&adapter_a.params())?;

        // Run B: 3 steps -> checkpoint -> drop -> resume in fresh Trainer C -> 3 steps
        let train_b = Training::new(
            lora_spec(1..=2),
            tiny_config().text().num_experts,
            dev.clone(),
        );
        let (model_b, _, _dir_b) = train_b.load(|| tiny_model(&dev, DType::F32))?;
        let adapter_b = train_b.adapter();
        for (v, vals) in adapter_b.params().iter().zip(&init_vals) {
            v.set(&Tensor::from_vec(vals.clone(), v.shape().clone(), &dev)?)?;
        }
        let ckpt_dir = tempfile::tempdir().map_err(hanzo_ml::Error::msg)?;
        let mut losses_b = Vec::new();
        {
            let mut trainer_b = Trainer::new(&model_b, adapter_b.clone(), train_config(10))?;
            for _ in 0..3 {
                losses_b.push(trainer_b.train_step(&batch)?.loss);
            }
            trainer_b.checkpoint(ckpt_dir.path())?;
        }
        // Zero adapter weights before resuming so resume must restore both weights and moments.
        for v in adapter_b.params() {
            v.set(&Tensor::zeros(v.shape(), v.dtype(), &dev)?)?;
        }
        let mut trainer_c = Trainer::new(&model_b, adapter_b.clone(), train_config(10))?;
        trainer_c.resume(ckpt_dir.path())?;
        assert_eq!(trainer_c.step_count(), 3);
        for _ in 0..3 {
            losses_b.push(trainer_c.train_step(&batch)?.loss);
        }
        assert_eq!(trainer_c.step_count(), 6);
        let final_b = flat(&adapter_b.params())?;

        for (step, (la, lb)) in losses_a.iter().zip(&losses_b).enumerate() {
            assert!(
                (la - lb).abs() < 1e-6,
                "step {step} loss diverged after resume: uninterrupted={la} vs resumed={lb}"
            );
        }
        let mut max_param_diff = 0.0f32;
        for (va, vb) in final_a.iter().zip(&final_b) {
            for (x, y) in va.iter().zip(vb) {
                max_param_diff = max_param_diff.max((x - y).abs());
            }
        }
        assert!(
            max_param_diff < 1e-6,
            "resumed AdamW final params diverged from uninterrupted by {max_param_diff:e}"
        );
        Ok(())
    }

    /// End-to-end semantic memory compiler parity test:
    /// 1) Trains dense `zen7_lora` on tiny Zen 7 fixture with activation checkpointing (`checkpoint: true`)
    ///    and full composite loss (`L_answer + lambda_p L_preservation + lambda_i L_interference + lambda_r L_routing + lambda_q L_quantization`),
    /// 2) Exports to both BF16 and INT8 `CompressedDeltaBundle` with `parent_base_sha256` provenance,
    /// 3) Loads via `CompressedDeltaBundle::load` & mounts via `CompressedDeltaPool`,
    /// 4) Proves mounted forward matches live LoRA forward (`< 1e-3`) while unmounted base is bit-exact (`0.0`).
    #[test]
    fn semantic_compiler_checkpointed_lora_to_compressed_delta_pool_parity() -> Result<()> {
        use crate::models::zen7_adapters::CompressedDeltaSpec;
        use crate::models::zen7_lora::{
            export_lora_to_compressed_delta_bundle, fake_quantize_factor,
            CompressedDeltaExportOptions, LoraSpec, Training,
        };
        use crate::models::zen7_train::{AnchorExample, CompositeWeights, Trainer};
        use hanzo_quant::{CompressedDeltaBundle, FactorEncoding};

        let mut configs = vec![(Device::Cpu, DType::F32)];
        if let Ok(cuda) = Device::new_cuda(0) {
            configs.push((cuda, DType::BF16));
        }

        for (dev, dtype) in configs {
            let spec = LoraSpec {
                rank: 2,
                alpha: 4.0,
                layers: 2..=3,
                attention: true,
                shared: true,
                routed: false,
            };
            let train = Training::new(spec, tiny_config().text().num_experts, dev.clone())
                .with_linear_attn_out(true);
            let (trained, _, _src_dir) = train.load(|| tiny_model(&dev, dtype))?;
            let adapter = train.adapter();
            assert!(!adapter.modules.is_empty());

            // Capture anchor before training (when B=0 so model == frozen base).
            let anchor = AnchorExample::capture(&trained, vec![2, 4, 6, 8], 1.0, &dev)?;
            seed_adapter(&adapter, &dev)?;

            let mut cfg = train_config(8);
            cfg.checkpoint = true;
            let mut trainer = Trainer::new(&trained, adapter.clone(), cfg)?;
            let batch = examples();
            let comp_weights = CompositeWeights {
                lambda_p: 0.05,
                lambda_i: 0.01,
                lambda_r: 0.05,
                lambda_q: 0.05,
                quant_encoding: FactorEncoding::Bf16,
            };
            let first = trainer.train_step_composite(
                &batch,
                &[anchor.clone()],
                &[],
                &[3, 6, 11],
                &comp_weights,
            )?;
            let mut last = first;
            for _ in 1..4 {
                last = trainer.train_step_composite(
                    &batch,
                    &[anchor.clone()],
                    &[],
                    &[3, 6, 11],
                    &comp_weights,
                )?;
            }
            assert!(
                last.loss_answer < first.loss_answer,
                "{dev:?} ({dtype:?}): answer loss did not fall: {} -> {}",
                first.loss_answer,
                last.loss_answer
            );

            let tmp = tempfile::tempdir().map_err(hanzo_ml::Error::msg)?;
            let base_sha =
                crate::models::zen7_adapters::compute_canonical_base_sha256(_src_dir.path())
                    .map_err(|e| hanzo_ml::Error::msg(e.to_string()))?;
            let toks = [1u32, 5, 9, 3, 7, 2, 11];
            let ids = Tensor::new(&toks[..], &dev)?.unsqueeze(0)?;

            for (enc, label, tol) in [
                (FactorEncoding::Bf16, "bf16", 1e-3f32),
                (FactorEncoding::Int8PerRow, "int8", 1e-3f32),
            ] {
                let bundle_path = tmp.path().join(format!("compiled_{label}.safetensors"));
                let opts = CompressedDeltaExportOptions {
                    encoding: enc,
                    parent_base_sha256: Some(base_sha.clone()),
                    base_model: Some("zen7-tiny-test".into()),
                    gdn_tiled_v_heads: trained.gdn_tiled_v_heads(),
                };
                let report = export_lora_to_compressed_delta_bundle(&adapter, &bundle_path, &opts)?;
                assert_eq!(report.modules_exported, adapter.modules.len());
                assert!(report.skipped_modules.is_empty());
                assert_eq!(
                    report.parent_base_sha256.as_deref(),
                    Some(base_sha.as_str())
                );

                // Verify direct CompressedDeltaBundle::load works with zero dense materialization.
                let loaded_bundle = CompressedDeltaBundle::load(&bundle_path, &dev)?;
                assert_eq!(loaded_bundle.len(), adapter.modules.len());
                assert!(loaded_bundle.resident_bytes() > 0);

                // Verify CompressedDeltaSpec recovers parent_base_sha256 from __metadata__.
                let cspec = CompressedDeltaSpec::from_path("zen7-mem", &bundle_path)
                    .map_err(|e| hanzo_ml::Error::msg(e.to_string()))?;
                assert_eq!(cspec.parent_base_sha256.as_deref(), Some(base_sha.as_str()));

                // Snapshot original F32 factors, temporarily apply quantized factors to trained
                // model so live LoRA forward uses the exact exported factor values.
                let saved_factors: Vec<(Tensor, Tensor)> = adapter
                    .modules
                    .values()
                    .map(|f| {
                        Ok((
                            f.a.as_tensor().detach().copy()?,
                            f.b.as_tensor().detach().copy()?,
                        ))
                    })
                    .collect::<Result<_>>()?;
                let scale = adapter.spec.scale();
                for f in adapter.modules.values() {
                    let a_q = fake_quantize_factor(f.a.as_tensor(), enc)?.detach();
                    let b_q =
                        (fake_quantize_factor(&(f.b.as_tensor() * scale)?, enc)? / scale)?.detach();
                    f.a.set(&a_q)?;
                    f.b.set(&b_q)?;
                }
                let want = trained
                    .forward_train(&ids)?
                    .narrow(1, toks.len() - 1, 1)?
                    .to_dtype(DType::F32)?
                    .to_device(&Device::Cpu)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                for (f, (orig_a, orig_b)) in adapter.modules.values().zip(saved_factors) {
                    f.a.set(&orig_a)?;
                    f.b.set(&orig_b)?;
                }

                // Clean un-adapted serving model + CompressedDeltaPool mount.
                // Use `new_with_adapter_layers(&[0..=3])` so NVFP4 layers use the same 3-bank
                // kernel as the training load rather than comparing fused vs 3-bank FP4 rounding.
                let served_dir = tempfile::tempdir().map_err(hanzo_ml::Error::msg)?;
                let served_files = tiny_checkpoint(served_dir.path())?;
                let (served_vb, _) = Recorder::over(&served_files, dtype, &dev)?;
                let mut served = ModelWeights::new_with_adapter_layers(
                    &tiny_config(),
                    served_vb,
                    &served_files,
                    Box::new(DummyDeviceMapper {
                        nm_device: dev.clone(),
                    }),
                    AttentionImplementation::Eager,
                    dtype,
                    &[0..=3],
                )?;
                served.reset_single_slot_cache()?;
                // Verify fail-closed lineage rejection on mismatched parent_base_sha256.
                let bad_spec = cspec.clone().with_parent_base_sha256("f".repeat(64));
                assert!(
                    served.register_compressed_delta_bundle(bad_spec).is_err(),
                    "mismatched parent_base_sha256 must fail closed"
                );
                let run = |m: &ModelWeights, sku: Option<&str>| -> Result<Vec<f32>> {
                    m.reset_single_slot_cache()?;
                    m.forward_with_batch_memory_and_adapters(
                        &ids,
                        &[Vec::new()],
                        &[0],
                        vec![(toks.len() - 1, 1)],
                        None,
                        &[crate::memory::RequestMemoryScope::none()],
                        &[],
                        &[],
                        &[sku.map(str::to_string)],
                    )?
                    .to_dtype(DType::F32)?
                    .to_device(&Device::Cpu)?
                    .flatten_all()?
                    .to_vec1::<f32>()
                };
                let base_before = run(&served, None)?;
                served
                    .register_compressed_delta_bundle(cspec)
                    .map_err(|e| hanzo_ml::Error::msg(e.to_string()))?;

                let mounted = run(&served, Some("zen7-mem"))?;
                let base_while_mounted = run(&served, None)?;
                assert_eq!(
                    base_while_mounted, base_before,
                    "{dev:?} ({label}): base logits mutated while CompressedDeltaBundle mounted"
                );

                let max_diff = |a: &[f32], b: &[f32]| {
                    a.iter()
                        .zip(b)
                        .map(|(x, y)| (x - y).abs())
                        .fold(0.0f32, f32::max)
                };
                let rms = (want.iter().map(|v| v * v).sum::<f32>() / want.len() as f32)
                    .sqrt()
                    .max(1e-6);
                let rel_mount = max_diff(&mounted, &want) / rms;
                let rel_base = max_diff(&base_before, &want) / rms;
                // F32 (CPU & CUDA) matches within < 1e-3 (~1e-6); BF16 (7-bit mantissa) within < 3e-2.
                let eff_tol = if dtype == DType::BF16 { 3e-2 } else { tol };
                eprintln!(
                    "SEMANTIC_COMPILER {dev:?} ({label}, {dtype:?}): rel_mount={rel_mount:e}, rel_base={rel_base:e}"
                );
                assert!(
                    rel_base > 5.0 * rel_mount,
                    "{dev:?} ({label}, {dtype:?}): adapter must shift logits: rel_base={rel_base:e} vs rel_mount={rel_mount:e}"
                );
                assert!(
                    rel_mount < eff_tol,
                    "{dev:?} ({label}, {dtype:?}): mounted CompressedDeltaPool logits diverged from live LoRA by {rel_mount:e} (tol={eff_tol:e})"
                );

                // Unmount rollback must be bit-exact 0.0 diff and 0 resident bytes.
                assert!(served.unmount_compressed_delta_bundle("zen7-mem"));
                assert_eq!(served.compressed_delta_resident_bytes(), 0);
                let after_unmount = run(&served, Some("zen7-mem"))?;
                assert_eq!(
                    after_unmount, base_before,
                    "{dev:?} ({label}): unmount did not restore bit-exact base logits"
                );
            }
        }
        Ok(())
    }

    /// Direct first-order autograd on sparse Layer-1 PLE rows (`PleRowTable`) + Layer-1
    /// `ple.value_proj` LoRA with activation checkpointing enabled and backbone frozen.
    #[test]
    fn ple_rows_and_layer1_value_lora_autograd_compile_and_export() -> Result<()> {
        use crate::memory::{MemoryBank, RowQuant};
        use crate::models::zen7_lora::{
            export_ple_value_lora_to_low_rank_delta, LoraSpec, Training,
        };
        use crate::models::zen7_train::{AnchorExample, CompositeWeights, PleRowTable, Trainer};

        let dev = Device::Cpu;
        let spec = LoraSpec {
            rank: 2,
            alpha: 4.0,
            layers: 3..=3,
            attention: false,
            shared: false,
            routed: false,
        };
        let train =
            Training::new(spec, tiny_config().text().num_experts, dev.clone()).with_ple_value(true);
        let (model, _, _dir) = train.load(|| tiny_model(&dev, DType::F32))?;
        let adapter = train.adapter();
        assert_eq!(adapter.modules.len(), 1);
        assert!(adapter
            .modules
            .keys()
            .next()
            .unwrap()
            .ends_with(".ple.value_proj"));

        let batch = examples();
        let mut target_rows = Vec::new();
        for ex in &batch {
            target_rows.extend(model.ple_hash_rows(&[], &ex.ids)?);
        }
        let ple_rows = PleRowTable::new(target_rows, model.ple_head_width()?, &dev)?;
        let anchor = AnchorExample::capture(&model, vec![2, 4, 6, 8], 1.0, &dev)?;

        let mut cfg = train_config(12);
        cfg.checkpoint = true;
        cfg.schedule.peak = 2e-2;
        let mut trainer = Trainer::new(&model, adapter.clone(), cfg)?.with_ple_rows(ple_rows)?;

        let cue_positions: Vec<Vec<usize>> = batch.iter().map(|_| vec![1, 2]).collect();
        let weights = CompositeWeights {
            lambda_p: 0.02,
            lambda_i: 0.005,
            lambda_r: 0.05,
            lambda_q: 0.0,
            quant_encoding: hanzo_quant::FactorEncoding::Bf16,
        };
        let first = trainer.train_step_composite(
            &batch,
            &[anchor.clone()],
            &cue_positions,
            &[3, 6, 11],
            &weights,
        )?;
        let mut last = first;
        for _ in 1..6 {
            last = trainer.train_step_composite(
                &batch,
                &[anchor.clone()],
                &cue_positions,
                &[3, 6, 11],
                &weights,
            )?;
        }
        assert!(
            last.loss_answer < first.loss_answer,
            "PLE row + value_proj autograd did not lower answer loss: {} -> {}",
            first.loss_answer,
            last.loss_answer
        );

        let mut bank = MemoryBank::new(
            "ple-autograd-test",
            "test",
            model.ple_head_width()?,
            RowQuant::Int8,
            crate::memory::MoDEGate::Constant { gain: 1.0 },
        );
        let rows_written = trainer
            .ple_rows()
            .unwrap()
            .export_to_memory_bank(&mut bank)?;
        assert!(rows_written > 0, "expected non-zero learned PLE rows");
        let lr_delta = export_ple_value_lora_to_low_rank_delta(&adapter)?
            .expect("ple.value_proj low-rank delta");
        assert_eq!(lr_delta.rank, 2);
        bank.value_proj_delta = Some(lr_delta);
        bank.validate()?;
        Ok(())
    }

    /// GGUF training-hook integration: `ModelWeights::from_gguf` inside `zen7_lora::Training`
    /// trains with checkpointing, exports to `CompressedDeltaBundle`, and matches live
    /// `CompressedDeltaPool` logits on a clean GGUF `ModelWeights` with `0.0` base rollback.
    #[test]
    fn gguf_training_hook_autograd_and_compressed_delta_parity() -> Result<()> {
        use crate::models::zen7_adapters::CompressedDeltaSpec;
        use crate::models::zen7_lora::{
            export_lora_to_compressed_delta_bundle, fake_quantize_factor,
            CompressedDeltaExportOptions, LoraSpec, Training,
        };
        use crate::models::zen7_train::Trainer;
        use hanzo_quant::FactorEncoding;

        let dev = Device::Cpu;
        let bytes = gguf(77)?;
        let spec = LoraSpec {
            rank: 2,
            alpha: 4.0,
            layers: 2..=3,
            attention: true,
            shared: true,
            routed: false,
        };
        let train = Training::new(spec, EXPERTS, dev.clone()).with_linear_attn_out(true);
        let trained = train.load(|| model(&bytes))?;
        let adapter = train.adapter();
        assert!(!adapter.modules.is_empty());
        seed_adapter(&adapter, &dev)?;

        let mut cfg = train_config(6);
        cfg.checkpoint = true;
        let mut trainer = Trainer::new(&trained, adapter.clone(), cfg)?;
        let batch = examples();
        let first = trainer.train_step(&batch)?;
        let mut last = first;
        for _ in 1..3 {
            last = trainer.train_step(&batch)?;
        }
        assert!(
            last.loss < first.loss,
            "GGUF training loss did not fall: {} -> {}",
            first.loss,
            last.loss
        );

        let tmp = tempfile::tempdir().map_err(hanzo_ml::Error::msg)?;
        let bundle_path = tmp.path().join("gguf_compiled.safetensors");
        let opts = CompressedDeltaExportOptions {
            encoding: FactorEncoding::Bf16,
            parent_base_sha256: None,
            base_model: Some("zen7-tiny-gguf".into()),
            gdn_tiled_v_heads: trained.gdn_tiled_v_heads(),
        };
        let report = export_lora_to_compressed_delta_bundle(&adapter, &bundle_path, &opts)?;
        assert_eq!(report.modules_exported, adapter.modules.len());

        // Apply BF16 rounding to live adapter factors to match exported BF16 bundle exactly.
        let scale = adapter.spec.scale();
        for f in adapter.modules.values() {
            let a_q = fake_quantize_factor(f.a.as_tensor(), FactorEncoding::Bf16)?;
            let b_q =
                (fake_quantize_factor(&(f.b.as_tensor() * scale)?, FactorEncoding::Bf16)? / scale)?;
            f.a.set(&a_q)?;
            f.b.set(&b_q)?;
        }
        let toks = [1u32, 5, 9, 3, 7, 2, 11];
        let ids = Tensor::new(&toks[..], &dev)?.unsqueeze(0)?;
        let want = trained
            .forward_train(&ids)?
            .narrow(1, toks.len() - 1, 1)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;

        let mut served = model(&bytes)?;
        let run = |m: &ModelWeights, sku: Option<&str>| -> Result<Vec<f32>> {
            m.reset_single_slot_cache()?;
            m.forward_with_batch_memory_and_adapters(
                &ids,
                &[Vec::new()],
                &[0],
                vec![(toks.len() - 1, 1)],
                None,
                &[crate::memory::RequestMemoryScope::none()],
                &[],
                &[],
                &[sku.map(str::to_string)],
            )?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()
        };
        let base_before = run(&served, None)?;
        let cspec = CompressedDeltaSpec::from_path("zen7-gguf-mem", &bundle_path)
            .map_err(|e| hanzo_ml::Error::msg(e.to_string()))?;
        served
            .register_compressed_delta_bundle(cspec)
            .map_err(|e| hanzo_ml::Error::msg(e.to_string()))?;
        let mounted = run(&served, Some("zen7-gguf-mem"))?;
        assert_eq!(run(&served, None)?, base_before);

        let max_diff = |a: &[f32], b: &[f32]| {
            a.iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max)
        };
        let rms = (want.iter().map(|v| v * v).sum::<f32>() / want.len() as f32)
            .sqrt()
            .max(1e-6);
        let rel_mount = max_diff(&mounted, &want) / rms;
        assert!(
            rel_mount < 1e-3,
            "GGUF mounted CompressedDeltaPool diverged from live LoRA by {rel_mount:e}"
        );
        assert!(served.unmount_compressed_delta_bundle("zen7-gguf-mem"));
        assert_eq!(run(&served, Some("zen7-gguf-mem"))?, base_before);
        Ok(())
    }

    #[test]
    fn latent_edit_e2e_unedited_zero_edited_restored_and_mixed_batch_isolation() -> Result<()> {
        use crate::latent_edit::{
            validate_and_compile_plan, LatentEditOp, LatentEditReceiptBuilder, LatentEditSpec,
            LatentEditStage, LatentEditTargetSpec, LatentTokenPositions,
        };

        let bytes = gguf(91)?;
        let m = model(&bytes)?;
        let caps = m.latent_edit_capabilities();
        assert!(caps.supported);
        assert!(caps.backend_qualified);
        assert_eq!(caps.backend, "cpu");
        assert_eq!(caps.num_hidden_layers, m.layers.len());
        assert_eq!(caps.hidden_size, m.tok_embeddings.hidden_size());

        // Snapshot base embedding weights before any edits to prove zero base-weight mutation.
        let emb_before = m
            .tok_embeddings
            .dequantize_table()?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;

        let toks_a = [1u32, 4, 7, 2];
        let toks_b = [3u32, 6, 2, 5];
        let ids_a = Tensor::new(&toks_a[..], &Device::Cpu)?.unsqueeze(0)?;
        let ids_b = Tensor::new(&toks_b[..], &Device::Cpu)?.unsqueeze(0)?;
        let ids_ab = Tensor::cat(&[&ids_a, &ids_b], 0)?;

        let run_one = |ids: &Tensor,
                       plan: Option<Arc<crate::latent_edit::LatentEditPlan>>,
                       rec: Option<Arc<LatentEditReceiptBuilder>>|
         -> Result<Vec<f32>> {
            m.reset_single_slot_cache()?;
            m.forward_with_batch_memory_adapters_and_latent_edits(
                ids,
                &[Vec::new()],
                &[0],
                vec![(toks_a.len() - 1, 1)],
                None,
                &[crate::memory::RequestMemoryScope::none()],
                &[],
                &[],
                &[],
                &[plan],
                &[rec],
            )?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()
        };

        // 1. Unedited baseline
        let base_a = run_one(&ids_a, None, None)?;
        let base_b = run_one(&ids_b, None, None)?;

        // 2. Zero-edit must be bit-exact with unedited baseline
        let zero_spec = LatentEditSpec {
            edit_id: Some("zero-e2e".into()),
            coordinate_revision: caps.coordinate_revision.clone(),
            expires_at_unix_ms: None,
            max_total_delta_l2_norm: None,
            targets: vec![
                LatentEditTargetSpec {
                    stage: LatentEditStage::PreLayerInput,
                    layer: Some(0),
                    positions: LatentTokenPositions::All,
                    op: LatentEditOp::AddVector {
                        vector: vec![0.0; caps.hidden_size],
                        scale: 1.0,
                    },
                    max_delta_l2_norm: None,
                },
                LatentEditTargetSpec {
                    stage: LatentEditStage::FinalNorm,
                    layer: None,
                    positions: LatentTokenPositions::Last,
                    op: LatentEditOp::ScaleShift {
                        scale: vec![1.0; caps.hidden_size],
                        shift: vec![0.0; caps.hidden_size],
                    },
                    max_delta_l2_norm: None,
                },
            ],
        };
        let zero_plan = Arc::new(
            validate_and_compile_plan(&zero_spec, &caps, crate::latent_edit::now_unix_ms())
                .map_err(|e| hanzo_ml::Error::Msg(e.to_string()))?,
        );
        let zero_rec = Arc::new(LatentEditReceiptBuilder::new(&zero_plan, "cpu"));
        let zero_a = run_one(
            &ids_a,
            Some(Arc::clone(&zero_plan)),
            Some(Arc::clone(&zero_rec)),
        )?;
        assert_eq!(
            zero_a, base_a,
            "zero-edit must be bit-exact with unedited baseline"
        );
        let z_receipt = zero_rec.snapshot(true);
        assert_eq!(z_receipt.applied_steps, 2);
        assert_eq!(z_receipt.total_delta_l2_norm, 0.0);

        // 3. Active multi-stage edit (PreLayerInput + PostLayerResidual + FinalNorm)
        let mut steer_vec = vec![0.0f32; caps.hidden_size];
        steer_vec[0] = 0.75;
        if caps.hidden_size > 1 {
            steer_vec[1] = -0.5;
        }
        let edit_spec = LatentEditSpec {
            edit_id: Some("steer-e2e".into()),
            coordinate_revision: caps.coordinate_revision.clone(),
            expires_at_unix_ms: None,
            max_total_delta_l2_norm: Some(100.0),
            targets: vec![
                LatentEditTargetSpec {
                    stage: LatentEditStage::PreLayerInput,
                    layer: Some(0),
                    positions: LatentTokenPositions::Last,
                    op: LatentEditOp::AddVector {
                        vector: steer_vec.clone(),
                        scale: 1.0,
                    },
                    max_delta_l2_norm: Some(10.0),
                },
                LatentEditTargetSpec {
                    stage: LatentEditStage::PostLayerResidual,
                    layer: Some(0),
                    positions: LatentTokenPositions::Last,
                    op: LatentEditOp::ProjectOutDirection {
                        direction: steer_vec.clone(),
                        strength: 0.5,
                    },
                    max_delta_l2_norm: Some(50.0),
                },
                LatentEditTargetSpec {
                    stage: LatentEditStage::FinalNorm,
                    layer: None,
                    positions: LatentTokenPositions::Last,
                    op: LatentEditOp::AddVector {
                        vector: steer_vec,
                        scale: 0.5,
                    },
                    max_delta_l2_norm: Some(10.0),
                },
            ],
        };
        let edit_plan = Arc::new(
            validate_and_compile_plan(&edit_spec, &caps, crate::latent_edit::now_unix_ms())
                .map_err(|e| hanzo_ml::Error::Msg(e.to_string()))?,
        );
        let edit_rec = Arc::new(LatentEditReceiptBuilder::new(&edit_plan, "cpu"));
        let edited_a = run_one(
            &ids_a,
            Some(Arc::clone(&edit_plan)),
            Some(Arc::clone(&edit_rec)),
        )?;
        let max_delta = base_a
            .iter()
            .zip(&edited_a)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_delta > 1e-3,
            "active latent edit must measurably change output logits (max_delta={max_delta:e})"
        );
        let receipt = edit_rec.snapshot(true);
        assert_eq!(receipt.applied_steps, 3);
        assert_eq!(receipt.per_layer.len(), 3);
        assert!(receipt.total_delta_l2_norm > 0.0);

        // 4. Subsequent unedited forward must be bit-exact with baseline (automatic discard)
        let restored_a = run_one(&ids_a, None, None)?;
        assert_eq!(
            restored_a, base_a,
            "subsequent unedited forward must restore bit-exact baseline"
        );
        let emb_after = m
            .tok_embeddings
            .dequantize_table()?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        assert_eq!(
            emb_before, emb_after,
            "base weights must remain byte-identical"
        );

        // 5. Mixed batch: row 0 edited, row 1 unedited -> row 1 strictly isolated
        let mixed_rec = Arc::new(LatentEditReceiptBuilder::new(&edit_plan, "cpu"));
        {
            let mut cache = m.cache.hybrid();
            cache.reset();
            let s0 = cache.allocate_seq().expect("slot 0") as u32;
            let s1 = cache.allocate_seq().expect("slot 1") as u32;
            cache.set_state_indices(Some(Tensor::new(&[s0, s1], &Device::Cpu)?));
            cache.set_state_indices_host(Some(vec![s0, s1]));
        }
        let mixed = m
            .forward_with_batch_memory_adapters_and_latent_edits(
                &ids_ab,
                &[Vec::new(), Vec::new()],
                &[0, 0],
                vec![(toks_a.len() - 1, 1), (toks_b.len() - 1, 1)],
                None,
                &[
                    crate::memory::RequestMemoryScope::none(),
                    crate::memory::RequestMemoryScope::none(),
                ],
                &[None, None],
                &[1, 1],
                &[None, None],
                &[Some(Arc::clone(&edit_plan)), None],
                &[Some(Arc::clone(&mixed_rec)), None],
            )?
            .to_dtype(DType::F32)?;
        let mixed_row0 = mixed.narrow(0, 0, 1)?.flatten_all()?.to_vec1::<f32>()?;
        let mixed_row1 = mixed.narrow(0, 1, 1)?.flatten_all()?.to_vec1::<f32>()?;
        let row0_diff_from_edited = mixed_row0
            .iter()
            .zip(&edited_a)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let row1_diff_from_base = mixed_row1
            .iter()
            .zip(&base_b)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            row0_diff_from_edited < 1e-4,
            "mixed batch edited row 0 diverged from standalone edited run by {row0_diff_from_edited:e}"
        );
        assert!(
            row1_diff_from_base < 1e-4,
            "mixed batch unedited row 1 leaked edit from row 0 (diff={row1_diff_from_base:e})"
        );
        Ok(())
    }

    /// End-to-end proof for the native Safetensors / MLX / BF16 / NVFP4 Zen 7 door
    /// (`Zen6Loader` -> `ModelWeights::new` -> `NormalModel`): streams `T = 1,024` tokens
    /// (`16x` past `max_seq_len = 64`) through full Zen 7 hybrid layers (`3 GDN + 1 QSA` +
    /// PLE n-gram + hyper-connections + MoE) with strictly O(1) bounded KV & QSA index caches,
    /// exact monotonic GDN recurrent state continuity, landmark promotions, and zero NaN/Inf/OOB.
    #[test]
    fn safetensors_zen7_qsa_sliding_streams_16x_past_max_seq_len() -> Result<()> {
        use crate::kv_cache::QsaSlidingWindowConfig;
        use crate::pipeline::NormalModel;

        let dev = Device::Cpu;
        let dtype = DType::BF16;

        // Enable Unlimited QSA Sliding Window scoped to this test thread:
        // S = 8 sinks, L = 8 landmarks, W = 32 recent window -> total cap = 48 (< max_seq_len = 64).
        let sw_cfg = QsaSlidingWindowConfig::zen7()
            .with_sink_tokens(8)
            .with_landmark_tokens(8)
            .with_window_tokens(32);
        let _guard = QsaSlidingWindowConfig::scoped_test_override(Some(sw_cfg));

        // Build a real native Safetensors Zen 7 checkpoint (NVFP4 + FP8 + BF16 + PLE + QSA)
        // with a deliberately small `max_position_embeddings = 64` and 3 GDN + 1 QSA layers.
        let dir = tempfile::tempdir().map_err(hanzo_ml::Error::msg)?;
        let files = tiny_checkpoint(dir.path())?;
        let mut cfg = tiny_config();
        cfg.text_config.max_position_embeddings = 64;
        assert_eq!(
            cfg.text_config.layer_types,
            vec![
                "linear_attention",
                "linear_attention",
                "linear_attention",
                "full_attention"
            ]
        );

        let (vb, _) = Recorder::over(&files, dtype, &dev)?;
        let model = ModelWeights::new(
            &cfg,
            vb,
            &files,
            Box::new(DummyDeviceMapper {
                nm_device: dev.clone(),
            }),
            AttentionImplementation::Eager,
            dtype,
        )?;
        assert_eq!(model.max_seq_len, 64);
        assert!(model.has_qsa());
        assert!(NormalModel::supports_qsa_sliding_window(&model));
        assert!(
            !model.can_use_decode_graph(&[1]),
            "CUDA/ROCm decode graphs must stay disabled while Unlimited QSA Sliding Window is active"
        );

        {
            let mut cache = model.cache.hybrid();
            let slot = cache.allocate_seq().expect("a free recurrent slot") as u32;
            cache.set_state_indices(Some(Tensor::new(&[slot], &dev)?));
            cache.set_state_indices_host(Some(vec![slot]));
        }

        // Stream T = 1,024 tokens (16x past max_seq_len = 64):
        // chunked prefill (2x32) + streaming multi-token chunks (14x64 + 32) + 32 single-token decode steps.
        const TOTAL_TOKENS: usize = 1024;
        let vocab = cfg.text_config.vocab_size as u32;
        let toks: Vec<u32> = (0..TOTAL_TOKENS)
            .map(|i| ((i * 37 + 13) as u32) % vocab)
            .collect();
        let mut chunks: Vec<usize> = vec![32, 32];
        chunks.extend(std::iter::repeat_n(64, 14));
        chunks.push(32);
        chunks.extend(std::iter::repeat_n(1, 32));
        assert_eq!(chunks.iter().sum::<usize>(), TOTAL_TOKENS);

        let mut at = 0usize;
        for &len in &chunks {
            let ids = Tensor::new(&toks[at..at + len], &dev)?.unsqueeze(0)?;
            let prior = vec![toks[at.saturating_sub(2)..at].to_vec()];
            let logits = model
                .forward(&ids, &prior, &[at], vec![(len - 1, 1)], None)?
                .to_dtype(DType::F32)?;
            assert_eq!(logits.dims(), &[1, 1, cfg.text_config.vocab_size]);
            let vals = logits.flatten_all()?.to_vec1::<f32>()?;
            assert!(
                vals.iter().all(|v| v.is_finite()),
                "non-finite logits at global offset {at} (len={len})"
            );
            at += len;
        }
        assert_eq!(at, TOTAL_TOKENS);

        // Verify strictly O(1) bounded KV & QSA index cache, exact monotonic GDN continuity across
        // all 3 GDN layers to 1,024, and active sliding evictions + landmark promotions.
        {
            let cache = model.cache.hybrid();
            assert_eq!(cache.caches.len(), 6); // 3 GDN + 1 QSA + 1 PLE side + 1 QSA index side

            for gdn_layer in 0..3 {
                match &cache.caches[gdn_layer] {
                    HybridLayerCache::Recurrent(pool) => {
                        assert_eq!(
                            pool.get_seqlen_offset(0),
                            TOTAL_TOKENS,
                            "GDN layer {gdn_layer} must advance monotonically to {TOTAL_TOKENS}"
                        );
                        let slot0 = Tensor::new(&[0u32], &dev)?;
                        let state_vals = pool
                            .gather_recurrent_state(&slot0)?
                            .to_dtype(DType::F32)?
                            .flatten_all()?
                            .to_vec1::<f32>()?;
                        assert!(
                            state_vals.iter().all(|v| v.is_finite()),
                            "GDN layer {gdn_layer} recurrent state must remain finite at T={TOTAL_TOKENS}"
                        );
                    }
                    other => panic!("expected GDN recurrent layer at {gdn_layer}, got {other:?}"),
                }
            }

            let kv_len = match &cache.caches[3] {
                HybridLayerCache::Attention(kv) => kv.current_seq_len(),
                other => panic!("expected QSA attention layer at 3, got {other:?}"),
            };
            let idx_len = match &cache.caches[5] {
                HybridLayerCache::Attention(idx) => idx.current_seq_len(),
                other => panic!("expected QSA index side cache at 5, got {other:?}"),
            };
            assert!(
                kv_len <= 48 && kv_len > 0,
                "QSA KV cache must stay strictly O(1) bounded <= 48 at T={TOTAL_TOKENS}, got {kv_len}"
            );
            assert_eq!(
                idx_len, kv_len,
                "QSA compressed index cache length must stay synchronized with KV cache"
            );

            let sliding = cache
                .qsa_sliding
                .first()
                .and_then(|s| s.as_ref())
                .expect("QSA sliding state must be populated for attention ordinal 0");
            assert_eq!(sliding.global_tokens_seen, TOTAL_TOKENS as u64);
            assert!(
                sliding.evictions > 0,
                "streaming 16x past max_seq_len must trigger sliding evictions"
            );
            assert!(
                sliding.landmark_promotions > 0,
                "QSA heavy-hitter landmark promotion must engage across 16x streaming"
            );
        }

        // Verify clean reset for a subsequent request with zero state contamination.
        {
            let mut cache = model.cache.hybrid();
            cache.reset();
            let slot = cache.allocate_seq().expect("re-allocated slot") as u32;
            cache.set_state_indices(Some(Tensor::new(&[slot], &dev)?));
            cache.set_state_indices_host(Some(vec![slot]));
        }
        let ids2 = Tensor::new(&toks[..16], &dev)?.unsqueeze(0)?;
        let logits2 = model
            .forward(&ids2, &[Vec::new()], &[0], vec![(15, 1)], None)?
            .to_dtype(DType::F32)?;
        assert!(logits2.flatten_all()?.to_vec1::<f32>()?.iter().all(|v| v.is_finite()));
        {
            let cache = model.cache.hybrid();
            let sliding = cache.qsa_sliding[0].as_ref().unwrap();
            assert_eq!(sliding.global_tokens_seen, 16);
            assert_eq!(sliding.evictions, 0);
        }

        Ok(())
    }

    /// Proves bounded-memory chunked eager prefill (`prefill_chunk = 128`) produces bit/near-identical
    /// logits (`< 1e-4`), identical GDN recurrent states, and identical QSA sliding-window states
    /// (`global_tokens_seen`, `evictions`, `landmark_promotions`, bounded KV length) vs unchunked
    /// prefill while streaming a single giant `1,024`-token prompt (`16x` past `max_seq_len = 64`),
    /// and continues cleanly into single-token decode at offset `1,024` as well as full-sequence
    /// multi-chunk logit extraction.
    #[test]
    fn safetensors_zen7_chunked_eager_prefill_matches_unchunked_16x_past_max_seq_len() -> Result<()>
    {
        use crate::kv_cache::QsaSlidingWindowConfig;

        let dev = Device::Cpu;
        let dtype = DType::F32;

        let dir = tempfile::tempdir().map_err(hanzo_ml::Error::msg)?;
        let files = tiny_checkpoint(dir.path())?;
        let mut cfg = tiny_config();
        cfg.text_config.max_position_embeddings = 64;

        let load_model = || -> Result<ModelWeights> {
            let (vb, _) = Recorder::over(&files, dtype, &dev)?;
            let model = ModelWeights::new(
                &cfg,
                vb,
                &files,
                Box::new(DummyDeviceMapper {
                    nm_device: dev.clone(),
                }),
                AttentionImplementation::Eager,
                dtype,
            )?;
            {
                let mut cache = model.cache.hybrid();
                let slot = cache.allocate_seq().expect("free recurrent slot") as u32;
                cache.set_state_indices(Some(Tensor::new(&[slot], &dev)?));
                cache.set_state_indices_host(Some(vec![slot]));
            }
            Ok(model)
        };

        const TOTAL_TOKENS: usize = 1024;
        let vocab = cfg.text_config.vocab_size as u32;
        let toks: Vec<u32> = (0..TOTAL_TOKENS)
            .map(|i| ((i * 37 + 13) as u32) % vocab)
            .collect();
        let next_tok = ((TOTAL_TOKENS * 37 + 13) as u32) % vocab;
        let prompt_ids = Tensor::new(toks.as_slice(), &dev)?.unsqueeze(0)?;
        let decode_ids = Tensor::new(&[next_tok], &dev)?.unsqueeze(0)?;
        let decode_prior = vec![toks[TOTAL_TOKENS - 2..TOTAL_TOKENS].to_vec()];

        // 1. Reference unchunked single-shot prefill (`prefill_chunk = 2048 > 1024`).
        let sw_unchunked = QsaSlidingWindowConfig::zen7()
            .with_sink_tokens(8)
            .with_landmark_tokens(8)
            .with_window_tokens(32)
            .with_prefill_chunk_tokens(Some(2048));
        let (ref_logits, ref_decode_logits, ref_gdn_states, ref_sliding_stats, ref_kv_len) = {
            let _guard = QsaSlidingWindowConfig::scoped_test_override(Some(sw_unchunked));
            let model = load_model()?;
            let logits = model
                .forward(
                    &prompt_ids,
                    &[Vec::new()],
                    &[0],
                    vec![(TOTAL_TOKENS - 1, 1)],
                    None,
                )?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            assert!(logits.iter().all(|v| v.is_finite()));

            let (gdn_states, stats, kv_len) = {
                let cache = model.cache.hybrid();
                let slot0 = Tensor::new(&[0u32], &dev)?;
                let mut gdn = Vec::new();
                for l in 0..3 {
                    let HybridLayerCache::Recurrent(pool) = &cache.caches[l] else {
                        panic!("expected GDN layer {l}");
                    };
                    assert_eq!(pool.get_seqlen_offset(0), TOTAL_TOKENS);
                    gdn.push(
                        pool.gather_recurrent_state(&slot0)?
                            .to_dtype(DType::F32)?
                            .flatten_all()?
                            .to_vec1::<f32>()?,
                    );
                }
                let HybridLayerCache::Attention(kv) = &cache.caches[3] else {
                    panic!("expected QSA attention layer");
                };
                let st = cache.qsa_sliding[0].as_ref().unwrap();
                (
                    gdn,
                    (
                        st.global_tokens_seen,
                        st.evictions,
                        st.evicted_tokens,
                        st.landmark_promotions,
                    ),
                    kv.current_seq_len(),
                )
            };

            let dec = model
                .forward(
                    &decode_ids,
                    &decode_prior,
                    &[TOTAL_TOKENS],
                    vec![(0, 1)],
                    None,
                )?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            (logits, dec, gdn_states, stats, kv_len)
        };

        // 2. Chunked eager prefill (`prefill_chunk = 128` -> 8 sequential 128-token chunks inside ONE forward).
        let sw_chunked = QsaSlidingWindowConfig::zen7()
            .with_sink_tokens(8)
            .with_landmark_tokens(8)
            .with_window_tokens(32)
            .with_prefill_chunk_tokens(Some(128));
        {
            let _guard = QsaSlidingWindowConfig::scoped_test_override(Some(sw_chunked));
            let model = load_model()?;
            let chunked_logits = model
                .forward(
                    &prompt_ids,
                    &[Vec::new()],
                    &[0],
                    vec![(TOTAL_TOKENS - 1, 1)],
                    None,
                )?
                .to_dtype(DType::F32)?;
            assert_eq!(chunked_logits.dims(), &[1, 1, cfg.text_config.vocab_size]);
            let chunked_vals = chunked_logits.flatten_all()?.to_vec1::<f32>()?;
            assert!(chunked_vals.iter().all(|v| v.is_finite()));

            let max_logit_diff = ref_logits
                .iter()
                .zip(&chunked_vals)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_logit_diff < 1e-4,
                "chunked vs unchunked prefill logits diverged: max_abs_diff={max_logit_diff}"
            );

            {
                let cache = model.cache.hybrid();
                let slot0 = Tensor::new(&[0u32], &dev)?;
                for l in 0..3 {
                    let HybridLayerCache::Recurrent(pool) = &cache.caches[l] else {
                        panic!("expected GDN layer {l}");
                    };
                    assert_eq!(pool.get_seqlen_offset(0), TOTAL_TOKENS);
                    let state = pool
                        .gather_recurrent_state(&slot0)?
                        .to_dtype(DType::F32)?
                        .flatten_all()?
                        .to_vec1::<f32>()?;
                    let max_state_diff = ref_gdn_states[l]
                        .iter()
                        .zip(&state)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    assert!(
                        max_state_diff < 1e-4,
                        "GDN layer {l} state diverged: max_abs_diff={max_state_diff}"
                    );
                }
                let HybridLayerCache::Attention(kv) = &cache.caches[3] else {
                    panic!("expected QSA attention layer");
                };
                assert_eq!(kv.current_seq_len(), ref_kv_len);
                assert!(kv.current_seq_len() <= 48);
                let st = cache.qsa_sliding[0].as_ref().unwrap();
                assert_eq!(st.global_tokens_seen, TOTAL_TOKENS as u64);
                assert_eq!(
                    (
                        st.global_tokens_seen,
                        st.evictions,
                        st.evicted_tokens,
                        st.landmark_promotions,
                    ),
                    ref_sliding_stats
                );
                assert!(st.evictions > 0);
                assert!(st.landmark_promotions > 0);
            }

            // Follow-up single-token decode step at offset 1,024 must match unchunked identically.
            let chunked_dec = model
                .forward(
                    &decode_ids,
                    &decode_prior,
                    &[TOTAL_TOKENS],
                    vec![(0, 1)],
                    None,
                )?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let max_dec_diff = ref_decode_logits
                .iter()
                .zip(&chunked_dec)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_dec_diff < 1e-4,
                "post-prefill decode logits diverged: max_abs_diff={max_dec_diff}"
            );
            {
                let cache = model.cache.hybrid();
                for l in 0..3 {
                    let HybridLayerCache::Recurrent(pool) = &cache.caches[l] else {
                        panic!("expected GDN layer {l}");
                    };
                    assert_eq!(pool.get_seqlen_offset(0), TOTAL_TOKENS + 1);
                }
                let st = cache.qsa_sliding[0].as_ref().unwrap();
                assert_eq!(st.global_tokens_seen, (TOTAL_TOKENS + 1) as u64);
            }
        }

        // 3. Multi-chunk full-sequence logit extraction (`context_lens = [(0, 1024)]` -> PerBatch path).
        let ref_all = {
            let _guard = QsaSlidingWindowConfig::scoped_test_override(Some(sw_unchunked));
            let model = load_model()?;
            model
                .forward(
                    &prompt_ids,
                    &[Vec::new()],
                    &[0],
                    vec![(0, TOTAL_TOKENS)],
                    None,
                )?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?
        };
        let chunked_all = {
            let _guard = QsaSlidingWindowConfig::scoped_test_override(Some(sw_chunked));
            let model = load_model()?;
            let t = model
                .forward(
                    &prompt_ids,
                    &[Vec::new()],
                    &[0],
                    vec![(0, TOTAL_TOKENS)],
                    None,
                )?
                .to_dtype(DType::F32)?;
            assert_eq!(t.dims(), &[1, TOTAL_TOKENS, cfg.text_config.vocab_size]);
            t.flatten_all()?.to_vec1::<f32>()?
        };
        let max_all_diff = ref_all
            .iter()
            .zip(&chunked_all)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_all_diff < 1e-4,
            "full-sequence chunked vs unchunked logits diverged: max_abs_diff={max_all_diff}"
        );

        Ok(())
    }

    #[test]
    fn safetensors_zen7_model_weights_zen8_ttt_overlay_step0_and_eviction() -> Result<()> {
        use crate::kv_cache::{QsaSlidingWindowConfig, Zen8TttConfig, Zen8TttOverlay};

        let dev = Device::Cpu;
        let dtype = DType::F32;
        let dir = tempfile::tempdir().map_err(hanzo_ml::Error::msg)?;
        let files = tiny_checkpoint(dir.path())?;
        let mut cfg = tiny_config();
        cfg.text_config.max_position_embeddings = 64;

        let hidden = cfg.text_config.hidden_size;
        let ttt_cfg_build = Zen8TttConfig::zen8()
            .with_num_heads(2)
            .with_mem_head_dim(8)
            .with_mem_ff_dim(32);
        let overlay = Zen8TttOverlay::new_orthogonal_for_layers(&[3], hidden, &ttt_cfg_build, &dev)?;
        let overlay_path = dir.path().join("zen8_overlay.safetensors");
        overlay.save_safetensors(&overlay_path, false)?;

        let sw_cfg = QsaSlidingWindowConfig::zen7()
            .with_sink_tokens(8)
            .with_landmark_tokens(0)
            .with_window_tokens(32)
            .with_prefill_chunk_tokens(Some(64)); // cap = 40

        let toks: Vec<u32> = (0..128)
            .map(|i| ((i % 4) + 1) as u32 % cfg.text_config.vocab_size as u32)
            .collect();
        let prompt_ids = Tensor::new(toks.as_slice(), &dev)?.unsqueeze(0)?;

        let load_model = || -> Result<ModelWeights> {
            let (vb, _) = Recorder::over(&files, dtype, &dev)?;
            let model = ModelWeights::new(
                &cfg,
                vb,
                &files,
                Box::new(DummyDeviceMapper {
                    nm_device: dev.clone(),
                }),
                AttentionImplementation::Eager,
                dtype,
            )?;
            {
                let mut cache = model.cache.hybrid();
                let slot = cache.allocate_seq().expect("free recurrent slot") as u32;
                cache.set_state_indices(Some(Tensor::new(&[slot], &dev)?));
                cache.set_state_indices_host(Some(vec![slot]));
            }
            Ok(model)
        };

        // 1. Plain Unlimited QSA baseline (Zen 8 TTT OFF)
        let plain_logits = {
            let _sw = QsaSlidingWindowConfig::scoped_test_override(Some(sw_cfg));
            let _z8 = Zen8TttConfig::scoped_test_override(None);
            let model = load_model()?;
            model
                .forward(&prompt_ids, &[Vec::new()], &[0], vec![(127, 1)], None)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?
        };

        // 2. Unlimited QSA + Zen 8 TTT loaded from safetensors overlay (Step-0 gamma_ttt = 0.0)
        let z8_logits = {
            let _sw = QsaSlidingWindowConfig::scoped_test_override(Some(sw_cfg));
            let z8_cfg = ttt_cfg_build.clone().with_overlay_path(Some(overlay_path));
            let _z8 = Zen8TttConfig::scoped_test_override(Some(z8_cfg));
            let model = load_model()?;
            let out = model
                .forward(&prompt_ids, &[Vec::new()], &[0], vec![(127, 1)], None)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            {
                let mut cache = model.cache.hybrid();
                let ttt = cache.zen8_ttt[0]
                    .as_ref()
                    .expect("zen8_ttt layer 0 state must be populated on QSA sliding forward");
                assert!(ttt.evictions_seen > 0, "must have processed eviction boundaries");
                cache.reset();
                let ttt_after_reset = cache.zen8_ttt[0].as_ref().unwrap();
                assert_eq!(ttt_after_reset.evictions_seen, 0);
                assert_eq!(ttt_after_reset.tokens_absorbed, 0);
            }
            out
        };

        let max_diff = plain_logits
            .iter()
            .zip(&z8_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!("[Zen8 E2E ModelWeights Step-0] max_abs_diff={max_diff:.3e}");
        assert_eq!(
            max_diff, 0.0,
            "Full ModelWeights Zen 8 TTT Step-0 must be bit-exact 0.0 vs plain Unlimited QSA"
        );
        Ok(())
    }
}
