#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

//! zen6's QSA: attention restricted to the best compressed key groups.
//!
//! A weight-free indexer projects `heads` query heads and one key head of width `dim` from the
//! block input. Each run of `ratio` raw keys pools into one compressed key. A query scores every
//! visible group by `Σ_h ReLU(q_h·kc_j)/√dim`, keeps the best `blocks`, and attends their tokens
//! plus its own open tail group: at most `width = blocks·ratio + ratio - 1` tokens, so QSA is
//! exactly dense attention for sequences of up to `width` tokens.
//!
//! # The index
//!
//! Beside its K/V, each attention layer keeps an index entry of two rows per token, `dim` wide
//! and one head: in K the compressed key of group `j` at the group's last token
//! `ratio·j + ratio - 1` and zero at every other token, in V the token's raw key. Rows per token
//! give the index the K/V's own slots, so everything the engine does to a sequence's cache
//! (paging, prefix reuse, trimming a rejected draft, swapping a sequence out) keeps the two
//! consistent with no bookkeeping of QSA's own. A chunk closes the groups that end inside it from
//! its own raw keys and the at most `ratio - 1` raw keys before it, read back from the index.
//!
//! # The forward
//!
//! Every forward projects the indexer and writes the index. While no query of the forward sees
//! more than `blocks` groups every query keeps every token up to its own, so the layer runs its
//! dense attention unchanged. Past that, each sequence
//!
//! 1. reads its `G = len / ratio` compressed keys from the index;
//! 2. scores its queries against them on the device, as many queries at a time as keep the
//!    scores within [`SCORE_BYTES`], and ranks each query's groups on the host by the served
//!    kernel's rule ([`select`]);
//! 3. groups consecutive queries while attending the union of their tokens under a mask spends
//!    at most twice the scores their own selections need, gathers each union's K/V rows once,
//!    and runs the QSA kernel's arithmetic ([`softmax_pv`]) over it under a mask, grouped-query
//!    heads folded into rows ([`sparse`]).
//!
//! Per layer and sequence, `n` queries at context `T` cost `O(n·T/ratio·heads·dim)` to score and
//! `O(n·width)` rows of attention, against `O(n·T)` for dense attention; a decode step reads the
//! `T/ratio` compressed keys and `width` K/V rows. The transients are bounded independently of
//! `T` except the compressed keys themselves: [`SCORE_BYTES`] of scores, [`UNION`] gathered
//! rows, and [`LOGITS`] mask entries.
//!
//! The top-k is the deterministic one: score descending, ties to the lower index.

use std::io::{Read, Seek};
use std::sync::Arc;

use hanzo_ml::{DType, Device, Result, Tensor, D};
use hanzo_nn::Linear;
use hanzo_quant::{QuantMethod, QuantMethodConfig, ShardedVarBuilder, UnquantLinear};
use rayon::prelude::*;

use crate::attention::AttentionMask;
use crate::gguf::Content;
use crate::layers::QRmsNorm;
use crate::models::quantized_qwen3_5_moe::{gguf_qmm, GatedFullAttention};
use crate::paged_attention::{AttentionBackendKind, PagedAttention};
use crate::pipeline::text_models_inputs_processor::{
    PagedAttentionInputMetadata, QsaDecodeGraphMetadata,
};
use crate::pipeline::KvCache;
use crate::utils::gguf_metadata::ContentMetadata;

/// Bytes of f32 scores one chunk of queries may hold, with their per-head terms: the served
/// kernel's logits workspace, 128 MiB.
const SCORE_BYTES: usize = 128 << 20;

/// Tokens whose K/V rows one group of queries gathers.
const UNION: usize = 1 << 15;

/// Mask entries, query rows times gathered tokens, of one group of queries.
const LOGITS: usize = 1 << 20;

/// Attention with the QSA kernel's math over dense causal keys, which is what QSA computes while
/// every visible key is selected (one tile), by [`softmax_pv`].
///
/// `q` `[b, hq, s, d]`, `k`/`v` `[b, hkv, L, d]` with the `s` queries at positions `L - s ..
/// L`; returns `[b, hq, s, d]` in `q`'s dtype.
pub(crate) fn attend(q: &Tensor, k: &Tensor, v: &Tensor) -> Result<Tensor> {
    let (b, hq, s, d) = q.dims4()?;
    let (_, hkv, l, _) = k.dims4()?;
    let group = hq / hkv;
    let expand = |t: &Tensor| -> Result<Tensor> {
        if group == 1 {
            return t.to_dtype(DType::F32);
        }
        t.to_dtype(DType::F32)?
            .unsqueeze(2)?
            .broadcast_as((b, hkv, group, l, d))?
            .reshape((b, hq, l, d))
    };
    let (k, v) = (expand(k)?, expand(v)?);
    let offset = l - s;
    let mask: Vec<f32> = (0..s)
        .flat_map(|i| {
            (0..l).map(move |j| {
                if j <= offset + i {
                    0.0
                } else {
                    f32::NEG_INFINITY
                }
            })
        })
        .collect();
    let mask = Tensor::from_vec(mask, (1, 1, s, l), q.device())?;
    softmax_pv(q, &k, &v, &mask)
}

/// The QSA kernel's attention arithmetic: f32 scores scaled by
/// `d^-0.5 · log2 e` plus the additive `mask`, `exp2` against the row max, the probabilities
/// rounded to the activation dtype for the PV product while the normalizer sums them unrounded,
/// an f32 PV, one division and one rounding. `q` `[.., m, d]`, `k`/`v` `[.., u, d]`, `mask`
/// broadcast to `[.., m, u]`; returns `[.., m, d]` in `q`'s dtype.
fn softmax_pv(q: &Tensor, k: &Tensor, v: &Tensor, mask: &Tensor) -> Result<Tensor> {
    let dtype = q.dtype();
    let d = q.dim(D::Minus1)?;
    let (k, v) = (k.to_dtype(DType::F32)?, v.to_dtype(DType::F32)?);
    let scale = ((d as f64).powf(-0.5) * std::f64::consts::LOG2_E) as f32;
    let scores = (q.to_dtype(DType::F32)?.matmul(&k.t()?.contiguous()?)? * f64::from(scale))?;
    let scores = scores.broadcast_add(mask)?;
    let max = scores.max_keepdim(D::Minus1)?;
    let p = (scores.broadcast_sub(&max)? * std::f64::consts::LN_2)?.exp()?;
    let l_sum = p.sum_keepdim(D::Minus1)?;
    let p = p.to_dtype(dtype)?.to_dtype(DType::F32)?;
    p.matmul(&v.contiguous()?)?
        .broadcast_div(&l_sum)?
        .to_dtype(dtype)
}

/// Unmasked variant of [`softmax_pv`] for single-query sparse decode where every gathered token
/// is selected (no mask allocation, host upload, or broadcast add).
fn softmax_pv_unmasked(q: &Tensor, k: &Tensor, v: &Tensor) -> Result<Tensor> {
    let dtype = q.dtype();
    let d = q.dim(D::Minus1)?;
    let (k, v) = (k.to_dtype(DType::F32)?, v.to_dtype(DType::F32)?);
    let scale = ((d as f64).powf(-0.5) * std::f64::consts::LOG2_E) as f32;
    let scores = (q.to_dtype(DType::F32)?.matmul(&k.t()?.contiguous()?)? * f64::from(scale))?;
    let max = scores.max_keepdim(D::Minus1)?;
    let p = (scores.broadcast_sub(&max)? * std::f64::consts::LN_2)?.exp()?;
    let l_sum = p.sum_keepdim(D::Minus1)?;
    let p = p.to_dtype(dtype)?.to_dtype(DType::F32)?;
    p.matmul(&v.contiguous()?)?
        .broadcast_div(&l_sum)?
        .to_dtype(dtype)
}

/// Single-query unmasked GQA attention over already-selected K/V rows (`q` `[heads, 1, head_dim]`,
/// `k`/`v` `[kv_heads, width, head_dim]`), returning `[heads, 1, head_dim]`.
fn attend_single_sparse(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
) -> Result<Tensor> {
    let fold = heads / kv_heads;
    let scale = 1.0f32 / (head_dim as f32).sqrt();
    #[cfg(feature = "metal")]
    if q.device().is_metal() {
        let q1 = q.unsqueeze(0)?.contiguous()?;
        let k1 = k.unsqueeze(0)?.contiguous()?;
        let v1 = v.unsqueeze(0)?.contiguous()?;
        let y = hanzo_nn::ops::sdpa(&q1, &k1, &v1, None, false, scale, 1.0)?;
        return y.squeeze(0);
    }
    if !q.device().is_cpu() {
        let q1 = q.unsqueeze(0)?.contiguous()?;
        let k1 = k.unsqueeze(0)?.contiguous()?;
        let v1 = v.unsqueeze(0)?.contiguous()?;
        let cfg = hanzo_ml::flash_attn::FlashAttnConfig {
            scale,
            softcap: 0.0,
            causal_mode: 0,
            sliding_window: 0,
            q_offset_override: 0,
        };
        if let Some(y) = hanzo_ml::flash_attn::try_flash_attn_contiguous(&q1, &k1, &v1, cfg)? {
            return y.squeeze(0);
        }
        #[cfg(feature = "cuda")]
        if q.device().is_cuda()
            && crate::using_flash_attn()
            && matches!(q.dtype(), DType::F16 | DType::BF16)
            && head_dim <= 256
            && head_dim % 8 == 0
        {
            let q_fa = q1.transpose(1, 2)?.contiguous()?;
            let k_fa = k1.transpose(1, 2)?.contiguous()?;
            let v_fa = v1.transpose(1, 2)?.contiguous()?;
            let sdpa_params = crate::attention::SdpaParams {
                n_kv_groups: fold,
                softcap: None,
                softmax_scale: scale,
                sliding_window: None,
                sinks: None,
            };
            let y = crate::attention::flash_attn(&q_fa, &k_fa, &v_fa, None, &sdpa_params)?;
            return y.transpose(1, 2)?.squeeze(0);
        }
    }
    let qg = q.contiguous()?.reshape((kv_heads, fold, head_dim))?;
    softmax_pv_unmasked(&qg, k, v)?.reshape((heads, 1, head_dim))
}

/// Shape of one layer's indexer and of its selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Config {
    /// Query heads.
    heads: usize,
    /// Width of each query head and of the single key head.
    dim: usize,
    /// Tokens pooled into one compressed key.
    ratio: usize,
    /// Groups kept per query.
    blocks: usize,
}

impl Config {
    /// Layer `layer`'s indexer from `attention.indexer.{head_count, key_length, top_k}` and its
    /// entry of `attention.compress_ratios`; `None` when that entry is 0 or absent (a GDN layer, or
    /// the MTP layer past the table). `top_k` counts tokens, so `blocks = top_k / ratio`.
    pub(crate) fn from_gguf(md: &ContentMetadata, layer: usize) -> Result<Option<Self>> {
        let msg = |e: anyhow::Error| hanzo_ml::Error::Msg(e.to_string());
        let ratio = match md
            .get_value::<Vec<i32>>("attention.compress_ratios")
            .map_err(msg)?
            .get(layer)
        {
            None | Some(0) => return Ok(None),
            Some(&r) => usize::try_from(r)
                .map_err(|_| hanzo_ml::Error::Msg(format!("layer {layer}: compress ratio {r}")))?,
        };
        let get = |key: &str| md.get_value::<u32>(key).map(|v| v as usize).map_err(msg);
        Self::new(
            get("attention.indexer.head_count")?,
            get("attention.indexer.key_length")?,
            ratio,
            get("attention.indexer.top_k")?,
        )
        .map(Some)
        .map_err(|e| hanzo_ml::Error::Msg(format!("layer {layer}: {e}")))
    }

    /// `heads` query heads `dim` wide keeping `tokens` per query in groups of `ratio`.
    pub(crate) fn new(heads: usize, dim: usize, ratio: usize, tokens: usize) -> Result<Self> {
        // Every value positive and the budget a whole number of groups.
        if heads == 0 || dim == 0 || ratio == 0 || tokens == 0 || !tokens.is_multiple_of(ratio) {
            hanzo_ml::bail!("QSA heads {heads}, dim {dim}, top_k {tokens}, ratio {ratio}");
        }
        Ok(Self {
            heads,
            dim,
            ratio,
            blocks: tokens / ratio,
        })
    }

    /// Selection width: `blocks` whole groups plus a tail of at most `ratio - 1` tokens.
    pub(crate) fn width(&self) -> usize {
        self.blocks * self.ratio + self.ratio - 1
    }

    /// Tokens per compressed key group.
    pub(crate) fn ratio(&self) -> usize {
        self.ratio
    }

    /// Width of each indexer query/key head.
    pub(crate) fn dim(&self) -> usize {
        self.dim
    }

    /// Return a config with the same indexer geometry (`heads`, `dim`, `ratio`) and a dynamic
    /// token budget `override_top_k`, rounded down to whole compressed groups (`>= 1` group).
    pub(crate) fn with_top_k_override(&self, override_top_k: usize) -> Self {
        let blocks = (override_top_k / self.ratio).max(1);
        Self { blocks, ..*self }
    }

    /// Whether two QSA configs share the exact same indexer projection geometry (`heads`, `dim`,
    /// `ratio`), allowing dynamic per-step `blocks` / `top_k` overrides.
    pub(crate) fn compatible_with(&self, other: &Self) -> bool {
        self.heads == other.heads && self.dim == other.dim && self.ratio == other.ratio
    }

    /// Groups a query at `p` sees: those complete by `p`, `(p + 1) / ratio`.
    fn visible(&self, p: usize) -> usize {
        (p + 1) / self.ratio
    }
}

/// Graph-key phase for a QSA single-token decode step.
#[cfg_attr(not(any(feature = "cuda", feature = "rocm", test)), allow(dead_code))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DecodeGraphMode {
    /// Dense QSA (`B == 1`, `offset + 1 <= cfg.width()`): 2 graph variants per bucket
    /// (`closes_group = false` for non-closing steps, `true` for `(offset + 1) % ratio == 0`).
    Dense { closes_group: bool },
    /// Batched dense QSA (`B > 1`, every `offset + 1 <= cfg.width()`): ONE graph variant per
    /// `(B, block_table_bucket)` covering arbitrary combinations of closing and non-closing
    /// sequences via fixed-address `batch_prior_tokens`, `batch_group_start_pos`, and
    /// `batch_close_mask` buffers.
    DenseBatched,
    /// Batched sparse/mixed QSA (`B > 1`, any `offset + 1 > cfg.width()`): ONE graph variant per
    /// `(B, bucket)` covering arbitrary combinations of dense (`visible_g <= blocks`), sparse
    /// (`visible_g > blocks`), closing/non-closing phases, and recurrent slot permutations via
    /// fixed-address batched control buffers and fused paged QSA CUDA kernels.
    SparseBatched { cap_groups: usize },
    /// Sparse QSA (`B == 1`, `offset + 1 > cfg.width()`): `ratio` graph variants per block-table
    /// bucket (`phase = (offset + 1) % ratio`, where `phase == 0` closes a group with
    /// `tail_len = 0` and `phase > 0` is non-closing with `tail_len = phase`), with fixed padded
    /// compressed-key length `cap_groups >= visible_g`.
    Sparse { phase: usize, cap_groups: usize },
}

#[cfg_attr(not(any(feature = "cuda", feature = "rocm", test)), allow(dead_code))]
impl DecodeGraphMode {
    pub(crate) fn for_step(
        cfg: Config,
        offset: usize,
        table_blocks: usize,
        block_size: usize,
    ) -> Self {
        let phase = (offset + 1) % cfg.ratio;
        let closes_group = phase == 0;
        if offset + 1 <= cfg.width() {
            Self::Dense { closes_group }
        } else {
            let visible_g = cfg.visible(offset);
            let cap_groups = ((table_blocks.saturating_mul(block_size)) / cfg.ratio).max(visible_g);
            Self::Sparse { phase, cap_groups }
        }
    }

    pub(crate) fn for_batched_step(
        cfg: Config,
        offsets: &[usize],
        table_blocks: usize,
        block_size: usize,
    ) -> Self {
        if offsets.iter().all(|&o| o + 1 <= cfg.width()) {
            Self::DenseBatched
        } else {
            let max_visible_g = offsets.iter().map(|&o| cfg.visible(o)).max().unwrap_or(0);
            let cap_groups =
                ((table_blocks.saturating_mul(block_size)) / cfg.ratio).max(max_visible_g);
            Self::SparseBatched { cap_groups }
        }
    }

    pub(crate) fn closes_group(&self) -> bool {
        match *self {
            Self::Dense { closes_group } => closes_group,
            Self::DenseBatched | Self::SparseBatched { .. } => true,
            Self::Sparse { phase, .. } => phase == 0,
        }
    }

    pub(crate) fn sparse_out_width(&self, cfg: Config) -> Option<usize> {
        match *self {
            Self::Dense { .. } | Self::DenseBatched => None,
            Self::SparseBatched { cap_groups } => Some(cap_groups),
            Self::Sparse { phase, .. } => Some(cfg.blocks * cfg.ratio + phase),
        }
    }

    pub(crate) fn cap_groups(&self) -> Option<usize> {
        match *self {
            Self::Dense { .. } | Self::DenseBatched => None,
            Self::SparseBatched { cap_groups } | Self::Sparse { cap_groups, .. } => {
                Some(cap_groups)
            }
        }
    }
}

/// Returns `true` when this QSA single-token decode step must read back prior index or main KV
/// rows inside the decode graph, which is not yet supported for packed `DType::U32`
/// (`Int8`/`Q4`/`Q3`) caches (those steps run eagerly via `Layout::rows` instead of graph capture).
#[cfg_attr(not(any(feature = "cuda", feature = "rocm", test)), allow(dead_code))]
pub(crate) fn decode_graph_needs_packed_kv_read(cfg: Config, offsets: &[usize]) -> bool {
    if offsets.len() > 1 {
        return true;
    }
    offsets
        .iter()
        .any(|&pos| pos + 1 > cfg.width() || (cfg.ratio > 1 && (pos + 1) % cfg.ratio == 0))
}

/// Packed per-step `U32` control words `[visible_g, tail_start, tail_len, prior_0..prior_{r-2}]`
/// (6 u32s for `ratio == 4`), refreshed in place before `cudaGraphLaunch` / `hipGraphLaunch`.
#[cfg_attr(not(any(feature = "cuda", feature = "rocm", test)), allow(dead_code))]
pub(crate) fn decode_graph_step_words(cfg: Config, offset: usize) -> Vec<u32> {
    let visible_g = cfg.visible(offset);
    let tail_start = visible_g * cfg.ratio;
    let tail_len = (offset + 1).saturating_sub(tail_start);
    let mut words = Vec::with_capacity(3 + (cfg.ratio - 1).max(1));
    words.push(visible_g as u32);
    words.push(tail_start as u32);
    words.push(tail_len as u32);
    if cfg.ratio > 1 {
        let base = offset.saturating_sub(cfg.ratio - 1);
        for k in 0..(cfg.ratio - 1) {
            words.push((base + k) as u32);
        }
    } else {
        words.push(offset as u32);
    }
    words
}

/// Batched sparse decode-graph control words (`4 * B` `U32`s) refreshed in place before
/// `cudaGraphLaunch`:
/// - `[0..3*B]`: `row_meta` triples `[visible_g[b], 0, 0]` for `try_qsa_topk_expand`
/// - `[3*B..4*B]`: `ctx_lens` `[offset[b] + 1]` for fused paged index score & sparse decode.
#[cfg_attr(not(any(feature = "cuda", feature = "rocm", test)), allow(dead_code))]
pub(crate) fn decode_graph_batched_sparse_step_words(cfg: Config, offsets: &[usize]) -> Vec<u32> {
    let b_sz = offsets.len();
    let mut words = Vec::with_capacity(b_sz * 4);
    for &offset in offsets {
        words.push(cfg.visible(offset) as u32);
        words.push(0u32);
        words.push(0u32);
    }
    for &offset in offsets {
        words.push((offset + 1) as u32);
    }
    words
}

/// Batched dense decode-graph control vectors for `B > 1` sequences:
/// - `prior_tokens`: `[B * (ratio - 1).max(1)]` logical prior token IDs for closing rows (`0` else)
/// - `group_start_pos`: `[B]` RoPE positions for group compression (`offset - (ratio - 1)` or `0`)
/// - `close_mask`: `[B]` `1.0f32` when `(offset + 1) % ratio == 0`, else `0.0f32`.
#[cfg_attr(not(any(feature = "cuda", feature = "rocm", test)), allow(dead_code))]
pub(crate) fn decode_graph_batched_dense_controls(
    cfg: Config,
    offsets: &[usize],
) -> (Vec<u32>, Vec<u32>, Vec<f32>) {
    let num_prior = (cfg.ratio - 1).max(1);
    let b_sz = offsets.len();
    let mut prior_tokens = Vec::with_capacity(b_sz * num_prior);
    let mut group_start_pos = Vec::with_capacity(b_sz);
    let mut close_mask = Vec::with_capacity(b_sz);
    for &offset in offsets {
        let closes = (offset + 1) % cfg.ratio == 0;
        let base = if closes {
            offset.saturating_sub(cfg.ratio - 1)
        } else {
            0
        };
        if cfg.ratio > 1 {
            for k in 0..(cfg.ratio - 1) {
                prior_tokens.push(if closes { (base + k) as u32 } else { 0 });
            }
        } else {
            prior_tokens.push(base as u32);
        }
        group_start_pos.push(base as u32);
        close_mask.push(if closes { 1.0 } else { 0.0 });
    }
    (prior_tokens, group_start_pos, close_mask)
}

/// Immutable bucket-constant group-end logical token indices `[ratio - 1, 2*ratio - 1, ...]`
/// of length `cap_groups`, allocated once per sparse decode-graph bucket.
#[cfg_attr(not(any(feature = "cuda", feature = "rocm", test)), allow(dead_code))]
pub(crate) fn decode_graph_group_ends(cfg: Config, cap_groups: usize) -> Vec<u32> {
    (1..=cap_groups)
        .map(|j| (j * cfg.ratio - 1) as u32)
        .collect()
}

/// One layer's indexer. The q/k norms are Gemma norms: the GGUF carries their `1 + w` and the
/// safetensors checkpoint `w`, and either way they run as plain RMS norms, in f32 with `1 + w`.
pub(crate) struct Indexer {
    q: Arc<dyn QuantMethod>,
    k: Arc<dyn QuantMethod>,
    q_norm: QRmsNorm,
    k_norm: QRmsNorm,
    paged: Option<PagedAttention>,
    cfg: Config,
}

impl Indexer {
    /// `{prefix}.indexer.{q_proj, k_proj, q_norm, k_norm}`: the checkpoint's `index_qk_proj`
    /// split into its query rows and its key rows.
    pub(crate) fn from_gguf<R: Read + Seek>(
        ct: &mut Content<'_, R>,
        prefix: &str,
        cfg: Config,
        eps: f32,
        dev: &Device,
    ) -> Result<Self> {
        let mut tensor = |name: &str| ct.tensor(&format!("{prefix}.indexer.{name}.weight"), dev);
        Ok(Self {
            q: gguf_qmm(tensor("q_proj")?)?,
            k: gguf_qmm(tensor("k_proj")?)?,
            q_norm: QRmsNorm::new(tensor("q_norm")?, eps)?,
            k_norm: QRmsNorm::new(tensor("k_norm")?, eps)?,
            paged: PagedAttention::new(cfg.dim, dev, None).ok(),
            cfg,
        })
    }

    /// `{vb}.{index_qk_proj, q_layernorm, k_layernorm}` of a safetensors checkpoint
    /// (`...self_attn.indexer`): the projection's first `heads·dim` rows are the queries and the
    /// next `dim` the key, which the GGUF stores as `q_proj` and `k_proj`; the norms are `w`, held
    /// as `1 + w` in f32.
    pub(crate) fn new(
        vb: &ShardedVarBuilder,
        cfg: Config,
        hidden: usize,
        eps: f64,
    ) -> Result<Self> {
        Self::new_with_quant(vb, cfg, hidden, eps, &None, false)
    }

    pub(crate) fn new_with_quant(
        vb: &ShardedVarBuilder,
        cfg: Config,
        hidden: usize,
        eps: f64,
        quant: &Option<hanzo_quant::QuantizedConfig>,
        folded: bool,
    ) -> Result<Self> {
        let rows = cfg.heads * cfg.dim;
        let norm = |name: &str| -> Result<QRmsNorm> {
            let w = vb.get_with_hints_dtype(
                (cfg.dim,),
                &format!("{name}.weight"),
                Default::default(),
                DType::F32,
            )?;
            let w = if folded { w } else { (w + 1.0)? };
            Ok(QRmsNorm::from_weight(w, eps))
        };
        let p = vb.pp("index_qk_proj");
        let (q, k): (Arc<dyn QuantMethod>, Arc<dyn QuantMethod>) = match quant {
            Some(qcfg) if p.contains_tensor("scales") => {
                let Some((bits, group_size)) = qcfg.afq_at(&p.prefix()) else {
                    hanzo_ml::bail!("{} is missing AFQ config", p.prefix());
                };
                let total = rows + cfg.dim;
                let w_q = p.get_with_hints_dtype(
                    (total, hidden * bits / 32),
                    "weight",
                    Default::default(),
                    DType::U32,
                )?;
                let scales =
                    p.get_with_hints((total, hidden / group_size), "scales", Default::default())?;
                let biases =
                    p.get_with_hints((total, hidden / group_size), "biases", Default::default())?;
                let q_lin: Arc<dyn QuantMethod> = hanzo_quant::AfqLayer::from_parts(
                    w_q.narrow(0, 0, rows)?.contiguous()?,
                    scales.narrow(0, 0, rows)?.contiguous()?,
                    biases.narrow(0, 0, rows)?.contiguous()?,
                    None,
                    bits,
                    group_size,
                )?;
                let k_lin: Arc<dyn QuantMethod> = hanzo_quant::AfqLayer::from_parts(
                    w_q.narrow(0, rows, cfg.dim)?.contiguous()?,
                    scales.narrow(0, rows, cfg.dim)?.contiguous()?,
                    biases.narrow(0, rows, cfg.dim)?.contiguous()?,
                    None,
                    bits,
                    group_size,
                )?;
                (q_lin, k_lin)
            }
            _ => {
                let qk = vb.get((rows + cfg.dim, hidden), "index_qk_proj.weight")?;
                let linear = |w: Tensor| -> Result<Arc<dyn QuantMethod>> {
                    Ok(Arc::new(UnquantLinear::new(
                        QuantMethodConfig::Unquantized(Linear::new(w, None)),
                    )?))
                };
                (
                    linear(qk.narrow(0, 0, rows)?)?,
                    linear(qk.narrow(0, rows, cfg.dim)?)?,
                )
            }
        };
        Ok(Self {
            q,
            k,
            q_norm: norm("q_layernorm")?,
            k_norm: norm("k_layernorm")?,
            paged: PagedAttention::new(cfg.dim, vb.device(), None).ok(),
            cfg,
        })
    }

    /// Writes compressed (`closed`) and raw key rows into the layer's paged index entry using
    /// the indexer's own FP8 scales (independent of the main attention K/V distribution).
    pub(crate) fn write_paged(
        &self,
        closed: &Tensor,
        raw: &Tensor,
        cache: &(Tensor, Tensor),
        meta: &PagedAttentionInputMetadata,
    ) -> Result<()> {
        let Some(paged) = &self.paged else {
            hanzo_ml::bail!("a paged index write without paged attention support");
        };
        paged.write(closed, raw, &cache.0, &cache.1, meta)
    }

    /// FP8 scales for this indexer's paged `(closed, raw)` index cache.
    pub(crate) fn kv_scales(&self) -> (Option<&Tensor>, Option<&Tensor>) {
        self.paged
            .as_ref()
            .map_or((None, None), PagedAttention::kv_scales)
    }

    /// This indexer's static QSA configuration.
    pub(crate) fn cfg(&self) -> Config {
        self.cfg
    }

    /// Queries `[B, S, heads, dim]`, normed in f32 and rounded once, then roped, and raw keys
    /// `[B, S, dim]` of `u` `[B, S, hidden]`; `cos_sin` holds the rotary tables at the chunk's
    /// positions.
    pub(crate) fn project(
        &self,
        u: &Tensor,
        cos_sin: &(Tensor, Tensor),
    ) -> Result<(Tensor, Tensor)> {
        let (b, s, _) = u.dims3()?;
        let q = self
            .q
            .forward(u)?
            .reshape((b, s, self.cfg.heads, self.cfg.dim))?
            .transpose(1, 2)?;
        let normed = self
            .q_norm
            .forward(&q.to_dtype(DType::F32)?)?
            .to_dtype(q.dtype())?;
        let q = rope(&normed, cos_sin)?.transpose(1, 2)?;
        Ok((q, self.k.forward(u)?))
    }

    /// Compressed keys `[G, dim]` of raw keys `[G·ratio, dim]` taken group by group: the f32
    /// mean, rounded to bf16, normed in f32 and rounded once to the raw keys' dtype, then roped at
    /// the group's first position `ratio·j`, where `cos_sin` holds one row per group.
    pub(crate) fn compress(&self, raw: &Tensor, cos_sin: &(Tensor, Tensor)) -> Result<Tensor> {
        let (n, dim) = raw.dims2()?;
        let r = self.cfg.ratio;
        if n % r != 0 {
            hanzo_ml::bail!("{n} raw keys do not fill groups of {r}");
        }
        let g = n / r;
        let pooled = (raw.to_dtype(DType::F32)?.reshape((g, r, dim))?.sum(1)? / r as f64)?
            .to_dtype(DType::BF16)?
            .to_dtype(DType::F32)?;
        let x = self
            .k_norm
            .forward(&pooled)?
            .to_dtype(raw.dtype())?
            .reshape((1, 1, g, dim))?;
        rope(&x, cos_sin)?.reshape((g, dim))
    }

    /// The index's K rows for a chunk, `[rows, dim]`: the compressed key of each group that closes
    /// inside the chunk at the group's last token, zero elsewhere. `raw` holds the chunk's first
    /// `n` raw keys, at positions `a..a + n`, and `prior` the `a % ratio` raw keys before them,
    /// the open group's head, which only a chunk that closes a group reads. The groups are roped
    /// by `attn`'s rotary at their first positions, as the served model ropes them with the main
    /// attention's.
    fn closed(
        &self,
        attn: &GatedFullAttention,
        raw: &Tensor,
        prior: Option<&Tensor>,
        a: usize,
        rows: usize,
    ) -> Result<Tensor> {
        let (n, dim) = raw.dims2()?;
        let r = self.cfg.ratio;
        let p = a % r;
        let zeros = |len: usize| Tensor::zeros((len, dim), raw.dtype(), raw.device());
        let groups = (p + n) / r;
        if groups == 0 {
            return zeros(rows);
        }
        if prior.map_or(0, |t| t.dim(0).unwrap_or(0)) != p {
            hanzo_ml::bail!("QSA: a chunk at {a} needs the {p} raw keys before it");
        }
        let keys = match prior {
            Some(prior) => Tensor::cat(&[prior, raw], 0)?,
            None => raw.clone(),
        };
        let first: Vec<u32> = (0..groups).map(|j| (a - p + j * r) as u32).collect();
        let planes = Tensor::from_vec(first.repeat(3), (3, 1, groups), raw.device())?;
        let kc = self.compress(
            &keys.narrow(0, 0, groups * r)?,
            &attn.rotary_cos_sin(&planes, raw.dtype())?,
        )?;
        // Each group as `ratio` rows with its key in the last, less the rows before the chunk.
        let placed = Tensor::cat(
            &[
                &Tensor::zeros((groups, r - 1, dim), kc.dtype(), kc.device())?,
                &kc.unsqueeze(1)?,
            ],
            1,
        )?
        .reshape((groups * r, dim))?
        .narrow(0, p, groups * r - p)?;
        Tensor::cat(&[&placed, &zeros(rows - (groups * r - p))?], 0)
    }
}

/// NeoX rotate-half RoPE over the leading `2·cos.dim(-1)` dims of each head of `x`
/// `[B, H, S, D]`, the rest passing through.
fn rope(x: &Tensor, (cos, sin): &(Tensor, Tensor)) -> Result<Tensor> {
    let d = x.dim(D::Minus1)?;
    let r = 2 * cos.dim(D::Minus1)?;
    let head = hanzo_nn::rotary_emb::rope(&x.narrow(D::Minus1, 0, r)?.contiguous()?, cos, sin)?;
    Tensor::cat(&[&head, &x.narrow(D::Minus1, r, d - r)?], D::Minus1)
}

/// `Σ_h ReLU(q_h·kc_j)/√dim` of queries `q` `[rows, heads, dim]` against compressed keys `kc`
/// `[G, dim]`, as `[rows, G]` f32 on their device. Products of bf16 values are exact in f32, so
/// this is the served kernel's arithmetic up to the order of its sums.
///
/// For decode and small batches (`rows <= 16 || rows * G < 65_536`), dispatches the fused
/// single-launch DSL kernel `try_qsa_index_score` (`grid = (G, rows, 1)`). For prefill chunks
/// (`rows > 16 && rows * G >= 65_536`), where `try_qsa_index_score` would launch up to 16.8M
/// scalar 64-thread CTAs per layer (398.5M CTAs across 16K prefill), routes directly to dense
/// F32 GEMM (`q_2d @ kc^T -> relu -> sum(heads) / sqrt(dim)`) with zero transpose copies.
fn scores(q: &Tensor, kc: &Tensor) -> Result<Tensor> {
    let (rows, heads, dim) = q.dims3()?;
    let g = kc.dim(0)?;
    let use_fused_scalar_dsl = rows <= 16 || rows.saturating_mul(g) < 65_536;
    if use_fused_scalar_dsl {
        if q.dtype() == kc.dtype() {
            if let Some(s) = hanzo_ml::dflash2_qsa::try_qsa_index_score(q, kc)? {
                return Ok(s);
            }
        } else if matches!(q.dtype(), DType::F32 | DType::F16 | DType::BF16)
            && matches!(kc.dtype(), DType::F32 | DType::F16 | DType::BF16)
        {
            let q32 = if q.dtype() == DType::F32 {
                q.clone()
            } else {
                q.to_dtype(DType::F32)?
            };
            let kc32 = if kc.dtype() == DType::F32 {
                kc.clone()
            } else {
                kc.to_dtype(DType::F32)?
            };
            if let Some(s) = hanzo_ml::dflash2_qsa::try_qsa_index_score(&q32, &kc32)? {
                return Ok(s);
            }
        }
    }
    scores_gemm_f32(q, kc, rows, heads, dim, g)
}

/// Dense F32 GEMM QSA index scorer: `[rows * heads, dim] @ [dim, G] -> relu -> sum(heads) / √dim`.
fn scores_gemm_f32(
    q: &Tensor,
    kc: &Tensor,
    rows: usize,
    heads: usize,
    dim: usize,
    g: usize,
) -> Result<Tensor> {
    let q_f32 = q
        .to_dtype(DType::F32)?
        .reshape((rows * heads, dim))?
        .contiguous()?;
    let kc_f32 = kc.to_dtype(DType::F32)?.contiguous()?;
    let s = q_f32
        .matmul(&kc_f32.t()?)?
        .relu()?
        .reshape((rows, heads, g))?
        .sum(1)?;
    s / (dim as f64).sqrt()
}

/// GPU-only top-`cfg.blocks` group IDs `[sparse_n, cfg.blocks]` (u32, ascending, padded with
/// `u32::MAX`) for consecutive query positions `pos_start..pos_start + sparse_n`, with ZERO
/// GPU->CPU synchronization. Returns `Ok(None)` if the GPU top-k kernel is unavailable.
fn select_top_groups_gpu(
    iq: &Tensor,
    kc: &Tensor,
    pos_start: usize,
    sparse_n: usize,
    cfg: &Config,
) -> Result<Option<Tensor>> {
    if iq.device().is_cpu() || sparse_n == 0 {
        return Ok(None);
    }
    let groups = kc.dim(0)?;
    let visible = |p: usize| cfg.visible(p).min(groups);
    let max_span = visible(pos_start + sparse_n - 1).max(1);
    let per = (SCORE_BYTES / (4 * (2 * cfg.heads + 1) * max_span)).max(1);
    let iq = iq.contiguous()?;
    let mut chunks = Vec::with_capacity(sparse_n.div_ceil(per));
    let mut offset = 0usize;
    while offset < sparse_n {
        let len = (sparse_n - offset).min(per);
        let cols = visible(pos_start + offset + len - 1);
        if cols == 0 {
            return Ok(None);
        }
        let s_gpu = scores(&iq.narrow(0, offset, len)?, &kc.narrow(0, 0, cols)?)?;
        let mut meta = Vec::with_capacity(len * 3);
        for r in 0..len {
            meta.push(visible(pos_start + offset + r) as u32);
            meta.push(0u32);
            meta.push(0u32);
        }
        let meta_t = Tensor::from_vec(meta, (len * 3,), iq.device())?;
        let Some(top_ids) =
            hanzo_ml::dflash2_qsa::try_qsa_topk_expand(&s_gpu, &meta_t, cfg.blocks, 1, cfg.blocks)?
        else {
            return Ok(None);
        };
        chunks.push(top_ids);
        offset += len;
    }
    if chunks.len() == 1 {
        Ok(Some(chunks.pop().unwrap()))
    } else {
        Ok(Some(Tensor::cat(&chunks, 0)?))
    }
}

/// Dense causal prefix attention over `[a .. a + dense_n)` where every query position satisfies
/// `p < cfg.width()` (so QSA keeps 100% of causal keys `0..=p`). Runs on ALL GPUs (`Metal`,
/// `CUDA`, `ROCm`, `Vulkan`) without CPU `select()` or CPU union/mask construction.
#[allow(clippy::too_many_arguments)]
fn try_dense_prefix_gpu(
    q_seq: &Tensor,
    main: &Pair<'_>,
    a: usize,
    dense_n: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
) -> Result<Option<Tensor>> {
    if dense_n <= 1 || q_seq.device().is_cpu() {
        return Ok(None);
    }
    let kv_len = a + dense_n;
    let dense_kv = match main {
        Pair::Eager(k_cache, v_cache) => Some((
            k_cache.narrow(2, 0, kv_len)?.contiguous()?,
            v_cache.narrow(2, 0, kv_len)?.contiguous()?,
        )),
        Pair::Paged { .. } => {
            let tokens_gpu = Tensor::arange(0u32, kv_len as u32, q_seq.device())?;
            if let (Some(k_rows), Some(v_rows)) = (
                main.try_rows_by_tokens(&tokens_gpu, true)?,
                main.try_rows_by_tokens(&tokens_gpu, false)?,
            ) {
                Some((
                    k_rows.unsqueeze(0)?.contiguous()?,
                    v_rows.unsqueeze(0)?.contiguous()?,
                ))
            } else {
                let toks: Vec<u32> = (0..kv_len as u32).collect();
                let at = main.at(&toks)?;
                Some((
                    main.keys(&at)?.unsqueeze(0)?.contiguous()?,
                    main.values(&at)?.unsqueeze(0)?.contiguous()?,
                ))
            }
        }
    };
    let Some((k_dense, v_dense)) = dense_kv else {
        return Ok(None);
    };
    let q_dense = q_seq.narrow(1, 0, dense_n)?.unsqueeze(0)?.contiguous()?;
    let scale = 1.0f32 / (head_dim as f32).sqrt();

    #[cfg(feature = "metal")]
    if q_seq.device().is_metal()
        && matches!(q_seq.dtype(), DType::BF16 | DType::F16)
        && matches!(head_dim, 32 | 64 | 72 | 80 | 96 | 128 | 256)
    {
        let y_dense = hanzo_nn::ops::sdpa(&q_dense, &k_dense, &v_dense, None, true, scale, 1.0)?
            .squeeze(0)?;
        crate::models::zen7_telemetry::record_qsa_dense_prefix_gpu(dense_n);
        return Ok(Some(y_dense));
    }

    if !q_seq.device().is_metal() {
        let fa_cfg = hanzo_ml::flash_attn::FlashAttnConfig::causal(scale);
        if let Some(y_dense) =
            hanzo_ml::flash_attn::try_flash_attn_contiguous(&q_dense, &k_dense, &v_dense, fa_cfg)?
        {
            crate::models::zen7_telemetry::record_qsa_dense_prefix_gpu(dense_n);
            return Ok(Some(y_dense.squeeze(0)?));
        }
        #[cfg(feature = "cuda")]
        if q_seq.device().is_cuda()
            && a == 0
            && crate::using_flash_attn()
            && matches!(q_seq.dtype(), DType::F16 | DType::BF16)
            && head_dim <= 256
            && head_dim % 8 == 0
        {
            let q_fa = q_dense.transpose(1, 2)?.contiguous()?;
            let k_fa = k_dense.transpose(1, 2)?.contiguous()?;
            let v_fa = v_dense.transpose(1, 2)?.contiguous()?;
            let sdpa_params = crate::attention::SdpaParams {
                n_kv_groups: heads / kv_heads,
                softcap: None,
                softmax_scale: scale,
                sliding_window: None,
                sinks: None,
            };
            let flash = crate::pipeline::text_models_inputs_processor::FlashParams::empty(true);
            let y_dense =
                crate::attention::flash_attn(&q_fa, &k_fa, &v_fa, Some(&flash), &sdpa_params)?
                    .transpose(1, 2)?
                    .squeeze(0)?;
            crate::models::zen7_telemetry::record_qsa_dense_prefix_gpu(dense_n);
            return Ok(Some(y_dense));
        }
    }

    // Portable GPU fallback (ROCm / Vulkan / Metal F32): standard tiled SDPA with causal mask.
    let mut mask_vals = vec![f32::NEG_INFINITY; dense_n * kv_len];
    for qi in 0..dense_n {
        let limit = (a + qi + 1).min(kv_len);
        mask_vals[qi * kv_len..qi * kv_len + limit].fill(0.0);
    }
    let mask = Tensor::from_vec(mask_vals, (1, 1, dense_n, kv_len), q_seq.device())?
        .to_dtype(q_seq.dtype())?;
    let sdpa_params = crate::attention::SdpaParams {
        n_kv_groups: heads / kv_heads,
        softcap: None,
        softmax_scale: scale,
        sliding_window: None,
        sinks: None,
    };
    let y_dense = crate::attention::Sdpa
        .run_attention_noflash(
            &q_dense,
            &k_dense,
            &v_dense,
            Some(&mask),
            &sdpa_params,
            true,
        )?
        .squeeze(0)?;
    crate::models::zen7_telemetry::record_qsa_dense_prefix_gpu(dense_n);
    Ok(Some(y_dense))
}

/// Fused zero-sync GPU QSA sparse prefill over `[dense_n..n)` (or `[0..n)` when `a >= cfg.width()`).
///
/// - On Metal (`BF16`/`F16`, `head_dim == 256`), uses the SIMD-group shared-SRAM kernels for both
///   `Pair::Eager` and `Pair::Paged` (`Key`/`Value` or `Hnd`, including fused `F8E4M3` dequant).
/// - On Vulkan (Intel Xe2 / AMD / NVIDIA), CUDA, ROCm, and Metal fallback (`F32` / other head dims),
///   dispatches the canonical cross-backend DSL `hanzo_ml::dflash2_qsa::try_qsa_sparse_prefill`.
fn try_sparse_prefill_gpu(
    q_sparse: &Tensor,
    iq_sparse: &Tensor,
    kc: &Tensor,
    main: &Pair<'_>,
    pos_start: usize,
    cfg: &Config,
) -> Result<Option<Tensor>> {
    let sparse_n = q_sparse.dim(1)?;
    if sparse_n == 0 || q_sparse.device().is_cpu() {
        return Ok(None);
    }
    let Some(top_groups) = select_top_groups_gpu(iq_sparse, kc, pos_start, sparse_n, cfg)? else {
        return Ok(None);
    };

    #[cfg(feature = "metal")]
    if q_sparse.device().is_metal() {
        match main {
            Pair::Eager(k_cache, v_cache) => {
                if let Some(y) = crate::metal::qsa::try_qsa_sparse_prefill_eager_metal(
                    q_sparse,
                    k_cache,
                    v_cache,
                    &top_groups,
                    cfg.ratio,
                    pos_start,
                )? {
                    crate::models::zen7_telemetry::record_qsa_sparse_prefill_metal(sparse_n);
                    return Ok(Some(y));
                }
            }
            Pair::Paged {
                k,
                v,
                k_scale,
                v_scale,
                layout,
                table,
                table_gpu,
                size,
                ..
            } => {
                let (k_layout, v_layout, kv_heads, x_vec) = match layout {
                    (Layout::Key, Layout::Value) => {
                        let (_, kvh, _, _, xv) = k.dims5()?;
                        (0u32, 1u32, kvh, xv)
                    }
                    (Layout::Hnd, Layout::Hnd) => {
                        let (_, kvh, _, _) = k.dims4()?;
                        (2u32, 2u32, kvh, 1usize)
                    }
                    _ => return Ok(None),
                };
                let owned_bt;
                let bt_gpu = match table_gpu {
                    Some(t) if t.device().same_device(q_sparse.device()) => t,
                    Some(t) => {
                        owned_bt = t.to_device(q_sparse.device())?;
                        &owned_bt
                    }
                    None => {
                        owned_bt = Tensor::from_slice(table, table.len(), q_sparse.device())?;
                        &owned_bt
                    }
                };
                if let Some(y) = crate::metal::qsa::try_qsa_sparse_prefill_paged_metal(
                    q_sparse,
                    k,
                    v,
                    *k_scale,
                    *v_scale,
                    &top_groups,
                    bt_gpu,
                    k_layout,
                    v_layout,
                    kv_heads,
                    *size,
                    x_vec,
                    cfg.ratio,
                    pos_start,
                )? {
                    crate::models::zen7_telemetry::record_qsa_sparse_prefill_metal(sparse_n);
                    return Ok(Some(y));
                }
            }
        }
    }

    // Cross-backend GPU DSL fallback (Vulkan Intel Xe2/AMD, CUDA, Metal F32 / non-256 head_dim).
    let out = match main {
        Pair::Eager(k_cache, v_cache) => {
            let (_, kv_heads, kv_stride, _) = k_cache.dims4()?;
            hanzo_ml::dflash2_qsa::try_qsa_sparse_prefill(
                q_sparse,
                k_cache,
                v_cache,
                &top_groups,
                None,
                kv_heads,
                kv_stride,
                cfg.ratio,
                pos_start,
                0,
                1,
                1,
            )?
        }
        Pair::Paged {
            k,
            v,
            layout,
            table,
            table_gpu,
            size,
            ..
        } => {
            let (kv_layout, kv_heads, x_vec) = match layout {
                (Layout::Key, Layout::Value) => {
                    let (_, kvh, _, _, xv) = k.dims5()?;
                    (1u32, kvh, xv)
                }
                (Layout::Hnd, Layout::Hnd) => {
                    let (_, kvh, _, _) = k.dims4()?;
                    (2u32, kvh, 1usize)
                }
                _ => return Ok(None),
            };
            let owned_bt;
            let bt_gpu = match table_gpu {
                Some(t) if t.device().same_device(q_sparse.device()) => t,
                Some(t) => {
                    owned_bt = t.to_device(q_sparse.device())?;
                    &owned_bt
                }
                None => {
                    owned_bt = Tensor::from_slice(table, table.len(), q_sparse.device())?;
                    &owned_bt
                }
            };
            hanzo_ml::dflash2_qsa::try_qsa_sparse_prefill(
                q_sparse,
                k,
                v,
                &top_groups,
                Some(bt_gpu),
                kv_heads,
                0,
                cfg.ratio,
                pos_start,
                kv_layout,
                *size,
                x_vec,
            )?
        }
    };
    if out.is_some() {
        crate::models::zen7_telemetry::record_qsa_sparse_prefill_dsl(sparse_n);
    }
    Ok(out)
}

/// Fused zero-sync ROCm/HIP QSA prefill & DFlash verify over `[pos_start..pos_start + n)`.
/// Supports both `Pair::Eager` and `Pair::Paged` (Standard 5D-K/4D-V and HND) in BF16/F16.
/// Splits any `pos < cfg.width()` prefix into direct causal dense HIP attention (`top_groups=None`,
/// zero score/topk work, zero N×N matrix) and runs GPU radix top-k + fused HIP sparse attention
/// on the `pos >= cfg.width()` tail with zero GPU->CPU syncs.
#[cfg(feature = "rocm")]
fn try_sparse_prefill_rocm(
    q_seq: &Tensor,
    iq_seq: &Tensor,
    kc: &Tensor,
    main: &Pair<'_>,
    pos_start: usize,
    cfg: &Config,
) -> Result<Option<Tensor>> {
    let n = q_seq.dim(1)?;
    if n == 0 || !q_seq.device().is_rocm() {
        return Ok(None);
    }

    let dispatch = |q_part: &Tensor,
                    top_groups: Option<&Tensor>,
                    p_start: usize|
     -> Result<Option<Tensor>> {
        match main {
            Pair::Eager(k_cache, v_cache) => crate::rocm::qsa::try_qsa_sparse_prefill_eager_rocm(
                q_part, k_cache, v_cache, top_groups, cfg.ratio, p_start,
            ),
            Pair::Paged {
                k,
                v,
                k_scale,
                v_scale,
                layout,
                table,
                table_gpu,
                size,
                ..
            } => {
                let is_hnd = match layout {
                    (Layout::Key, Layout::Value) => false,
                    (Layout::Hnd, Layout::Hnd) => true,
                    _ => return Ok(None),
                };
                let owned_bt;
                let bt_gpu = match table_gpu {
                    Some(t) if t.device().same_device(q_part.device()) => t,
                    Some(t) => {
                        owned_bt = t.to_device(q_part.device())?;
                        &owned_bt
                    }
                    None => {
                        owned_bt = Tensor::from_slice(table, table.len(), q_part.device())?;
                        &owned_bt
                    }
                };
                crate::rocm::qsa::try_qsa_sparse_prefill_paged_rocm(
                    q_part, k, v, *k_scale, *v_scale, bt_gpu, *size, is_hnd, top_groups, cfg.ratio,
                    p_start,
                )
            }
        }
    };

    let dense_n = if pos_start < cfg.width() {
        (cfg.width() - pos_start).min(n)
    } else {
        0
    };

    let y_dense = if dense_n > 0 {
        let q_dense = q_seq.narrow(1, 0, dense_n)?;
        let Some(y) = dispatch(&q_dense, None, pos_start)? else {
            return Ok(None);
        };
        if dense_n == n {
            return Ok(Some(y));
        }
        Some(y)
    } else {
        None
    };

    let sparse_n = n - dense_n;
    let q_sparse = if dense_n > 0 {
        q_seq.narrow(1, dense_n, sparse_n)?
    } else {
        q_seq.clone()
    };
    let iq_sparse = if dense_n > 0 {
        iq_seq.narrow(0, dense_n, sparse_n)?
    } else {
        iq_seq.clone()
    };
    let Some(top_groups) =
        select_top_groups_gpu(&iq_sparse, kc, pos_start + dense_n, sparse_n, cfg)?
    else {
        return Ok(None);
    };
    let Some(y_sparse) = dispatch(&q_sparse, Some(&top_groups), pos_start + dense_n)? else {
        return Ok(None);
    };
    if dense_n > 0 {
        crate::models::zen7_telemetry::record_qsa_dense_prefix_gpu(dense_n);
    }
    crate::models::zen7_telemetry::record_qsa_sparse_prefill_rocm(sparse_n);
    match y_dense {
        Some(yd) => Ok(Some(Tensor::cat(&[&yd, &y_sparse], 1)?)),
        None => Ok(Some(y_sparse)),
    }
}

/// Fused zero-sync CUDA QSA sparse prefill/verify over `[dense_n..n)` (or `[0..n)` when
/// `a >= cfg.width()`), supporting eager KV and paged KV (Standard BF16/F16, Standard `F8E4M3`
/// with scales, and FlashInfer HND BF16/F16).
#[cfg(feature = "cuda")]
fn try_sparse_prefill_cuda(
    q_sparse: &Tensor,
    iq_sparse: &Tensor,
    kc: &Tensor,
    main: &Pair<'_>,
    pos_start: usize,
    cfg: &Config,
) -> Result<Option<Tensor>> {
    if !crate::cuda::qsa::qsa_cuda_prefill_enabled() {
        return Ok(None);
    }
    let sparse_n = q_sparse.dim(1)?;
    if sparse_n == 0 || !q_sparse.device().is_cuda() {
        return Ok(None);
    }
    let Some(top_groups) = select_top_groups_gpu(iq_sparse, kc, pos_start, sparse_n, cfg)? else {
        return Ok(None);
    };
    let out = match main {
        Pair::Eager(k_cache, v_cache) => crate::cuda::qsa::try_qsa_sparse_prefill_eager_cuda(
            q_sparse,
            k_cache,
            v_cache,
            &top_groups,
            cfg.ratio,
            pos_start,
        )?,
        Pair::Paged {
            k,
            v,
            k_scale,
            v_scale,
            layout,
            table,
            table_gpu,
            size,
            ..
        } => {
            let paged_layout = match layout {
                (Layout::Key, Layout::Value) => {
                    let (_, _, _, _, x_vec) = k.dims5()?;
                    if k.dtype() == DType::F8E4M3 {
                        crate::cuda::qsa::QsaCudaPagedLayout::StandardFp8 { x_vec }
                    } else {
                        crate::cuda::qsa::QsaCudaPagedLayout::Standard { x_vec }
                    }
                }
                (Layout::Hnd, Layout::Hnd) => crate::cuda::qsa::QsaCudaPagedLayout::Hnd,
                _ => return Ok(None),
            };
            let owned_bt;
            let bt_gpu = match table_gpu {
                Some(t) if t.device().same_device(q_sparse.device()) => t,
                Some(t) => {
                    owned_bt = t.to_device(q_sparse.device())?;
                    &owned_bt
                }
                None => {
                    owned_bt = Tensor::from_slice(table, table.len(), q_sparse.device())?;
                    &owned_bt
                }
            };
            crate::cuda::qsa::try_qsa_sparse_prefill_paged_cuda(
                q_sparse,
                k,
                v,
                &top_groups,
                bt_gpu,
                paged_layout,
                *size,
                *k_scale,
                *v_scale,
                cfg.ratio,
                pos_start,
            )?
        }
    };
    if out.is_some() {
        crate::models::zen7_telemetry::record_qsa_sparse_prefill_cuda(sparse_n);
    }
    Ok(out)
}

/// Tokens each query attends, ascending: the tokens of its best `blocks` visible groups, then its
/// open tail group.
///
/// `q` `[S, heads, dim]` holds queries at positions `pos`; `kc` `[G, dim]` holds the sequence's
/// `G = len / ratio` compressed keys. A query at `p` sees group `j < min((p+1)/ratio, G)` and
/// scores it by [`scores`]. The groups are ranked as the served kernel ranks them ([`top`]) and
/// expanded with the tail. Only queries that must drop a group are scored, as many at a time as
/// keep their scores within [`SCORE_BYTES`].
pub(crate) fn select(
    q: &Tensor,
    kc: &Tensor,
    pos: &[usize],
    cfg: &Config,
) -> Result<Vec<Vec<u32>>> {
    let (rows, heads, dim) = q.dims3()?;
    let groups = kc.dim(0)?;
    if (heads, dim) != (cfg.heads, cfg.dim) || kc.dims() != [groups, cfg.dim] {
        hanzo_ml::bail!(
            "QSA query {:?} or keys {:?} disagree with {cfg:?}",
            q.dims(),
            kc.dims()
        );
    }
    if pos.len() != rows {
        hanzo_ml::bail!("{} positions for {rows} queries", pos.len());
    }
    let q = q.contiguous()?;
    let visible = |p: usize| cfg.visible(p).min(groups);
    let expand = |kept: Vec<usize>, p: usize| -> Vec<u32> {
        let tail = cfg.visible(p) * cfg.ratio..=p;
        kept.into_iter()
            .flat_map(|j| j * cfg.ratio..(j + 1) * cfg.ratio)
            .chain(tail)
            .map(|t| t as u32)
            .collect()
    };
    let mut out: Vec<Vec<u32>> = pos
        .iter()
        .map(|&p| {
            if visible(p) <= cfg.blocks {
                expand((0..visible(p)).collect(), p)
            } else {
                Vec::new()
            }
        })
        .collect();
    let ranked: Vec<usize> = (0..rows)
        .filter(|&i| visible(pos[i]) > cfg.blocks)
        .collect();
    let Some(span) = ranked.iter().map(|&i| visible(pos[i])).max() else {
        return Ok(out);
    };
    let per = (SCORE_BYTES / (4 * (2 * heads + 1) * span)).max(1);
    for chunk in ranked.chunks(per) {
        let cols = chunk.iter().map(|&i| visible(pos[i])).max().unwrap_or(0);
        let ids: Vec<u32> = chunk.iter().map(|&i| i as u32).collect();
        let ids = Tensor::from_vec(ids, chunk.len(), q.device())?;
        let s_gpu = scores(&q.index_select(&ids, 0)?, &kc.narrow(0, 0, cols)?)?;
        if !q.device().is_cpu() {
            // Canonical DSL GPU radix top-k: handles arbitrary `blocks` (e.g. Zen7 `blocks=512`)
            // and varying per-row causal `visible(pos[i])`, returning ascending group IDs.
            let mut meta = Vec::with_capacity(chunk.len() * 3);
            for &i in chunk {
                meta.push(visible(pos[i]) as u32);
                meta.push(0u32);
                meta.push(0u32);
            }
            let meta_t = Tensor::from_vec(meta, (chunk.len() * 3,), q.device())?;
            if let Some(top_ids) = hanzo_ml::dflash2_qsa::try_qsa_topk_expand(
                &s_gpu, &meta_t, cfg.blocks, 1, cfg.blocks,
            )? {
                crate::models::zen7_telemetry::record_qsa_gpu_to_cpu_sync();
                let top_rows = top_ids.to_vec2::<u32>()?;
                for (&i, top_row) in chunk.iter().zip(top_rows) {
                    let kept: Vec<usize> = top_row
                        .into_iter()
                        .take_while(|&idx| idx != u32::MAX)
                        .map(|idx| idx as usize)
                        .collect();
                    out[i] = expand(kept, pos[i]);
                }
                continue;
            }
        }
        if !q.device().is_cpu() {
            crate::models::zen7_telemetry::record_qsa_gpu_to_cpu_sync();
        }
        let s = s_gpu.to_vec2::<f32>()?;
        let rows: Vec<Vec<u32>> = chunk
            .par_iter()
            .zip(s.par_iter())
            .map(|(&i, row)| expand(top(&row[..visible(pos[i])], cfg.blocks), pos[i]))
            .collect();
        for (&i, row) in chunk.iter().zip(rows) {
            out[i] = row;
        }
    }
    Ok(out)
}

/// Indices of the `k` best scores, ascending, as the served DET top-k picks them: value
/// descending, ties to the lower index, -0 tying +0; every index when there are at most `k`.
fn top(score: &[f32], k: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..score.len()).collect();
    if k < idx.len() {
        let key = |i: usize| if score[i] == 0.0 { 0.0 } else { score[i] };
        idx.select_nth_unstable_by(k - 1, |&a, &b| key(b).total_cmp(&key(a)).then(a.cmp(&b)));
        idx.truncate(k);
        idx.sort_unstable();
    }
    idx
}

/// How a paged cache lays out one entry (hanzo-paged-attn `reshape_and_cache`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Layout {
    /// `[blocks, heads, dim / x, size, x]`, the standard key cache.
    Key,
    /// `[blocks, heads, dim, size]`, the standard value cache.
    Value,
    /// `[blocks, heads, size, dim]`, FlashInfer's key and value cache.
    Hnd,
    /// `[blocks, heads, size, dim / 4 + 1, 1]` `U32`, symmetric per-token int8 key cache.
    Int8Key,
    /// `[blocks, heads, size, dim / 4 + 1]` `U32`, symmetric per-token int8 value cache.
    Int8Value,
    /// `[blocks, heads, size, wpt / 2, 2]` `U32`, 4-bit RHT + group-64 Lloyd-Max key cache.
    Q4Key(usize),
    /// `[blocks, heads, size, wpt]` `U32`, 4-bit RHT + group-64 Lloyd-Max value cache.
    Q4Value(usize),
    /// `[blocks, heads, size, k_wpt, 1]` `U32`, 3-bit Polar-16 key cache.
    Q3Key(usize),
    /// `[blocks, heads, size, v_wpt]` `U32`, 3-bit Polar-128 value cache.
    Q3Value(usize),
}

impl Layout {
    /// The layouts of a paged `(K, V)` pair. Standard caches support BF16/F16/F32, scaled
    /// F8E4M3, and packed `U32` quantized caches (`Int8`, `Q4`, `Q3`); FlashInfer HND supports
    /// unquantized BF16/F16/F32.
    fn of(k: &Tensor, v: &Tensor) -> Result<(Self, Self)> {
        if k.dtype() != v.dtype() {
            hanzo_ml::bail!(
                "QSA paged KV cache dtypes disagree: {:?}/{:?}",
                k.dtype(),
                v.dtype()
            );
        }
        match AttentionBackendKind::from_cache(k, v) {
            AttentionBackendKind::Standard => {
                if k.rank() != 5 || v.rank() != 4 {
                    hanzo_ml::bail!(
                        "QSA Standard paged KV cache expects rank 5/4, got {}/{}",
                        k.rank(),
                        v.rank()
                    );
                }
                if k.dtype() == DType::U32 {
                    let k_dims = k.dims5()?;
                    let v_dims = v.dims4()?;
                    return match hanzo_paged_attn::kv_quant::PackedKvFormat::from_cache_shapes(
                        k_dims, v_dims,
                    ) {
                        Some(hanzo_paged_attn::kv_quant::PackedKvFormat::Int8 { .. }) => {
                            Ok((Self::Int8Key, Self::Int8Value))
                        }
                        Some(hanzo_paged_attn::kv_quant::PackedKvFormat::Q4 {
                            head_size, ..
                        }) => Ok((Self::Q4Key(head_size), Self::Q4Value(head_size))),
                        Some(hanzo_paged_attn::kv_quant::PackedKvFormat::Q3 {
                            head_size, ..
                        }) => Ok((Self::Q3Key(head_size), Self::Q3Value(head_size))),
                        None => hanzo_ml::bail!(
                            "QSA paged U32 KV cache has unrecognized packed shapes: key={k_dims:?}, value={v_dims:?}"
                        ),
                    };
                }
                if !matches!(
                    k.dtype(),
                    DType::BF16 | DType::F16 | DType::F32 | DType::F8E4M3
                ) {
                    hanzo_ml::bail!(
                        "QSA paged KV cache does not support {:?}/{:?}",
                        k.dtype(),
                        v.dtype()
                    );
                }
                Ok((Self::Key, Self::Value))
            }
            AttentionBackendKind::FlashInfer => {
                if !matches!(k.dtype(), DType::BF16 | DType::F16 | DType::F32) {
                    hanzo_ml::bail!(
                        "QSA FlashInfer paged KV cache does not support {:?}/{:?}",
                        k.dtype(),
                        v.dtype()
                    );
                }
                Ok((Self::Hnd, Self::Hnd))
            }
        }
    }

    /// Single-launch GPU gather `[heads, n, dim]` from a paged cache indexed directly by GPU
    /// `table_gpu` (`[num_logical_blocks]` u32) and `tokens_gpu` (`[n]` u32), with optional fused
    /// `F8E4M3` dequantization + scale. Returns `Ok(None)` when the DSL kernel is unavailable
    /// (e.g. CPU tensors, packed `U32` `Int8`/`Q4`/`Q3` caches, or unsupported dtype/backend).
    #[allow(clippy::too_many_arguments)]
    fn gather_tokens(
        self,
        cache: &Tensor,
        table_gpu: &Tensor,
        tokens_gpu: &Tensor,
        scale: Option<&Tensor>,
        target_dtype: Option<DType>,
    ) -> Result<Option<Tensor>> {
        let (layout_kind, heads, dim, block_size, x_vec) = match self {
            Self::Key => {
                let (_, heads, chunks, size, x) = cache.dims5()?;
                (0u32, heads, chunks * x, size, x)
            }
            Self::Value => {
                let (_, heads, dim, size) = cache.dims4()?;
                (1u32, heads, dim, size, 1usize)
            }
            Self::Hnd => {
                let (_, heads, size, dim) = cache.dims4()?;
                (2u32, heads, dim, size, 1usize)
            }
            Self::Int8Key
            | Self::Int8Value
            | Self::Q4Key(_)
            | Self::Q4Value(_)
            | Self::Q3Key(_)
            | Self::Q3Value(_) => return Ok(None),
        };
        hanzo_ml::dflash2_qsa::try_qsa_gather_paged_kv(
            cache,
            table_gpu,
            tokens_gpu,
            layout_kind,
            heads,
            dim,
            block_size,
            x_vec,
            scale,
            target_dtype,
        )
    }

    /// `(heads, dim, run, per_block, starts)` of a cache: a token's `dim` values for one head sit
    /// in runs of `run` contiguous elements, and viewing the cache as rows of `run` elements, the
    /// token at offset `o` of block `b` has its runs at `b·per_block + o + starts[i]`, head-major.
    fn runs(self, cache: &Tensor) -> Result<(usize, usize, usize, usize, Vec<u32>)> {
        Ok(match self {
            Self::Key => {
                let (_, heads, chunks, size, x) = cache.dims5()?;
                let starts = (0..heads * chunks).map(|c| (c * size) as u32).collect();
                (heads, chunks * x, x, heads * chunks * size, starts)
            }
            Self::Value => {
                let (_, heads, dim, size) = cache.dims4()?;
                let starts = (0..heads * dim).map(|c| (c * size) as u32).collect();
                (heads, dim, 1, heads * dim * size, starts)
            }
            Self::Hnd => {
                let (_, heads, size, dim) = cache.dims4()?;
                let starts = (0..heads).map(|h| (h * size) as u32).collect();
                (heads, dim, dim, heads * size, starts)
            }
            Self::Int8Key | Self::Q3Key(_) => {
                let (_, heads, size, wpt, _) = cache.dims5()?;
                let starts = (0..heads).map(|h| (h * size) as u32).collect();
                (heads, wpt, wpt, heads * size, starts)
            }
            Self::Q4Key(_) => {
                let (_, heads, size, half_wpt, two) = cache.dims5()?;
                let wpt = half_wpt * two;
                let starts = (0..heads).map(|h| (h * size) as u32).collect();
                (heads, wpt, wpt, heads * size, starts)
            }
            Self::Int8Value | Self::Q4Value(_) | Self::Q3Value(_) => {
                let (_, heads, size, wpt) = cache.dims4()?;
                let starts = (0..heads).map(|h| (h * size) as u32).collect();
                (heads, wpt, wpt, heads * size, starts)
            }
        })
    }

    /// Rows `[heads, n, dim]` of the tokens in blocks `block`, at offsets `offset`: one
    /// `index_select` over the cache viewed as rows of its longest contiguous run.
    /// Falls back to 64-bit safe block-first indexing when total flat rows exceed `u32::MAX`
    /// (e.g. >8.38M tokens in a 10M-context paged Value cache) so long-horizon generation never
    /// fails with u32 overflow. For an `F8E4M3` cache, dequantizes via `f32` with `scale` and
    /// rounds to `target_dtype`. For packed `U32` caches (`Int8`, `Q4`, `Q3`), unpacks the
    /// format-specific packed words back to `target_dtype` (applying inverse RHT for `Q4`/`Q3`).
    fn rows(
        self,
        cache: &Tensor,
        block: &Tensor,
        offset: &Tensor,
        scale: Option<&Tensor>,
        target_dtype: Option<DType>,
    ) -> Result<Tensor> {
        if matches!(
            self,
            Self::Int8Key
                | Self::Int8Value
                | Self::Q4Key(_)
                | Self::Q4Value(_)
                | Self::Q3Key(_)
                | Self::Q3Value(_)
        ) {
            let (heads, wpt, run, per_block, starts) = self.runs(cache)?;
            let head_dim = match self {
                Self::Int8Key | Self::Int8Value => (wpt.saturating_sub(1)) * 4,
                Self::Q4Key(d) | Self::Q4Value(d) | Self::Q3Key(d) | Self::Q3Value(d) => d,
                _ => unreachable!(),
            };
            let (n, dev) = (block.dim(0)?, cache.device());
            if n == 0 {
                let dt = target_dtype.unwrap_or(DType::F32);
                return Tensor::zeros((heads, 0, head_dim), dt, dev);
            }
            let runs = cache.elem_count() / run;
            let m = starts.len();
            let base = block
                .broadcast_mul(&Tensor::new(&[per_block as u32], dev)?)?
                .add(offset)?;
            let idx = base
                .unsqueeze(1)?
                .broadcast_add(&Tensor::from_vec(starts, (1, m), dev)?)?
                .flatten_all()?;
            let packed_host = cache
                .reshape((runs, run))?
                .index_select(&idx, 0)?
                .to_device(&Device::Cpu)?;
            // Vulkan's `index_select` copies raw 32-bit words into an F32-tagged buffer; recover
            // exact packed `u32` words via `f32::to_bits()`.
            let packed: Vec<Vec<u32>> = match packed_host.dtype() {
                DType::U32 => packed_host.to_vec2::<u32>()?,
                DType::F32 => packed_host
                    .to_vec2::<f32>()?
                    .into_iter()
                    .map(|r| r.into_iter().map(f32::to_bits).collect())
                    .collect(),
                dt => hanzo_ml::bail!("qsa packed KV cache unexpected gathered dtype {dt:?}"),
            };
            let mut out_f32 = vec![0.0f32; heads * n * head_dim];
            for tok in 0..n {
                for h in 0..heads {
                    let row = &packed[tok * heads + h];
                    let dst = (h * n + tok) * head_dim;
                    let slice = &mut out_f32[dst..dst + head_dim];
                    match self {
                        Self::Int8Key | Self::Int8Value => {
                            hanzo_paged_attn::quant::dequantize_token(row, head_dim, slice);
                        }
                        Self::Q4Key(_) | Self::Q4Value(_) => {
                            hanzo_paged_attn::kv_quant::q4_dequantize_token(row, head_dim, slice);
                        }
                        Self::Q3Key(_) => {
                            hanzo_paged_attn::kv_quant::q3_dequantize_key_token(
                                row, head_dim, slice,
                            );
                        }
                        Self::Q3Value(_) => {
                            hanzo_paged_attn::kv_quant::q3_dequantize_value_token(
                                row, head_dim, slice,
                            );
                        }
                        _ => unreachable!(),
                    }
                }
            }
            let out = Tensor::from_vec(out_f32, (heads, n, head_dim), dev)?;
            return match target_dtype {
                Some(dt) if dt != DType::F32 => out.to_dtype(dt),
                _ => Ok(out),
            };
        }
        let (heads, dim, run, per_block, starts) = self.runs(cache)?;
        let runs = cache.elem_count() / run;
        let mut out = if runs > u32::MAX as usize {
            // 64-bit safe block-first gather: select the referenced blocks `[n, ...]` (block count
            // is well within u32::MAX even at 10M+ tokens), then pick each token's offset within
            // its block.
            let n = block.dim(0)?;
            let gathered_blocks = cache.index_select(block, 0)?;
            let offsets = offset.to_vec1::<u32>()?;
            let mut per_token = Vec::with_capacity(n);
            match self {
                Self::Key => {
                    // gathered_blocks: [n, heads, chunks, size, x]
                    for (i, &o) in offsets.iter().enumerate() {
                        let tok = gathered_blocks
                            .narrow(0, i, 1)?
                            .narrow(3, o as usize, 1)?
                            .squeeze(3)?
                            .reshape((1, heads, dim))?;
                        per_token.push(tok);
                    }
                }
                Self::Value => {
                    // gathered_blocks: [n, heads, dim, size]
                    for (i, &o) in offsets.iter().enumerate() {
                        let tok = gathered_blocks
                            .narrow(0, i, 1)?
                            .narrow(3, o as usize, 1)?
                            .squeeze(3)?;
                        per_token.push(tok);
                    }
                }
                Self::Hnd => {
                    // gathered_blocks: [n, heads, size, dim]
                    for (i, &o) in offsets.iter().enumerate() {
                        let tok = gathered_blocks
                            .narrow(0, i, 1)?
                            .narrow(2, o as usize, 1)?
                            .squeeze(2)?;
                        per_token.push(tok);
                    }
                }
                Self::Int8Key
                | Self::Int8Value
                | Self::Q4Key(_)
                | Self::Q4Value(_)
                | Self::Q3Key(_)
                | Self::Q3Value(_) => unreachable!(),
            }
            Tensor::cat(&per_token, 0)?.transpose(0, 1)?.contiguous()?
        } else {
            let (n, dev) = (block.dim(0)?, cache.device());
            let m = starts.len();
            let base = block
                .broadcast_mul(&Tensor::new(&[per_block as u32], dev)?)?
                .add(offset)?;
            let idx = base
                .unsqueeze(1)?
                .broadcast_add(&Tensor::from_vec(starts, (1, m), dev)?)?
                .flatten_all()?;
            cache
                .reshape((runs, run))?
                .index_select(&idx, 0)?
                .reshape((n, heads, dim))?
                .transpose(0, 1)?
                .contiguous()?
        };
        if cache.dtype() == DType::F8E4M3 {
            out = out.to_dtype(DType::F32)?;
            if let Some(scale) = scale {
                let scale = if scale.device().same_device(out.device()) {
                    scale.clone()
                } else {
                    scale.to_device(out.device())?
                };
                out = out.broadcast_mul(&scale)?;
            }
            if let Some(dt) = target_dtype {
                out = out.to_dtype(dt)?;
            }
        }
        Ok(out)
    }
}

/// Where tokens of one sequence sit in a cache entry, on the entry's device.
#[derive(Clone)]
pub(crate) enum At {
    /// Positions on an eager cache's sequence axis, `[n]` u32.
    Eager(Tensor),
    /// Physical blocks and offsets in them, `[n]` u32 each, plus logical token ids `[n]` u32
    /// for single-launch GPU paged gathers.
    Paged {
        block: Tensor,
        offset: Tensor,
        tokens: Tensor,
    },
}

impl At {
    /// `tokens` of a sequence whose paged block table is `table` (blocks of `size` tokens), or of
    /// an eager sequence without one.
    fn new(tokens: &[u32], table: Option<(&[u32], usize)>, dev: &Device) -> Result<Self> {
        let n = tokens.len();
        let Some((table, size)) = table else {
            return Ok(Self::Eager(Tensor::from_slice(tokens, n, dev)?));
        };
        let (mut block, mut offset) = (Vec::with_capacity(n), Vec::with_capacity(n));
        for &t in tokens {
            let t = t as usize;
            let Some(&b) = table.get(t / size) else {
                hanzo_ml::bail!("QSA: token {t} lies past a {}-block table", table.len());
            };
            block.push(b);
            offset.push((t % size) as u32);
        }
        Ok(Self::Paged {
            block: Tensor::from_vec(block, n, dev)?,
            offset: Tensor::from_vec(offset, n, dev)?,
            tokens: Tensor::from_slice(tokens, n, dev)?,
        })
    }

    fn to_device(&self, dev: &Device) -> Result<Self> {
        Ok(match self {
            Self::Eager(t) => Self::Eager(t.to_device(dev)?),
            Self::Paged {
                block,
                offset,
                tokens,
            } => Self::Paged {
                block: block.to_device(dev)?,
                offset: offset.to_device(dev)?,
                tokens: tokens.to_device(dev)?,
            },
        })
    }
}

/// One sequence's `(K, V)` pair of a cache entry, read by token.
enum Pair<'a> {
    /// Eager tensors `[1, heads, capacity, dim]`, contiguous.
    Eager(Tensor, Tensor),
    /// A paged pair and the sequence's block table.
    Paged {
        k: &'a Tensor,
        v: &'a Tensor,
        k_scale: Option<&'a Tensor>,
        v_scale: Option<&'a Tensor>,
        target_dtype: Option<DType>,
        layout: (Layout, Layout),
        table: &'a [u32],
        table_gpu: Option<&'a Tensor>,
        size: usize,
    },
}

impl<'a> Pair<'a> {
    /// Sequence `b`'s rows of an eager cache.
    fn eager(cache: &KvCache, b: usize) -> Result<Self> {
        let KvCache::Normal { k, v } = cache else {
            hanzo_ml::bail!("QSA reads a normal eager KV cache");
        };
        let (Some(k), Some(v)) = (k.all_data(), v.all_data()) else {
            hanzo_ml::bail!("QSA read an empty eager KV cache");
        };
        Ok(Self::Eager(k.narrow(0, b, 1)?, v.narrow(0, b, 1)?))
    }

    /// A paged pair and the block table of the sequence reading it.
    #[allow(dead_code)]
    fn paged(cache: &'a (Tensor, Tensor), table: &'a [u32], size: usize) -> Result<Self> {
        Self::paged_with_scales(cache, (None, None), None, table, None, size)
    }

    /// A paged pair with optional FP8 dequantization scales and target output dtype.
    fn paged_with_scales(
        cache: &'a (Tensor, Tensor),
        scales: (Option<&'a Tensor>, Option<&'a Tensor>),
        target_dtype: Option<DType>,
        table: &'a [u32],
        table_gpu: Option<&'a Tensor>,
        size: usize,
    ) -> Result<Self> {
        let (k, v) = cache;
        Ok(Self::Paged {
            k,
            v,
            k_scale: scales.0,
            v_scale: scales.1,
            target_dtype,
            layout: Layout::of(k, v)?,
            table,
            table_gpu,
            size,
        })
    }

    fn at(&self, tokens: &[u32]) -> Result<At> {
        match self {
            Self::Eager(k, _) => At::new(tokens, None, k.device()),
            Self::Paged { k, table, size, .. } => At::new(tokens, Some((table, *size)), k.device()),
        }
    }

    /// K rows `[heads, n, dim]` of the tokens at `at`.
    fn keys(&self, at: &At) -> Result<Tensor> {
        self.rows(at, true)
    }

    /// V rows `[heads, n, dim]` of the tokens at `at`.
    fn values(&self, at: &At) -> Result<Tensor> {
        self.rows(at, false)
    }

    /// Zero-sync GPU gather `[heads, n, dim]` directly from device-resident logical `tokens_gpu`
    /// (`[n]` u32). Returns `Ok(None)` only when paged DSL gather is unavailable (e.g. CPU).
    fn try_rows_by_tokens(&self, tokens_gpu: &Tensor, key: bool) -> Result<Option<Tensor>> {
        match self {
            Self::Eager(k, v) => {
                let cache = if key { k } else { v };
                Ok(Some(cache.index_select(tokens_gpu, 2)?.squeeze(0)?))
            }
            Self::Paged {
                k,
                v,
                k_scale,
                v_scale,
                target_dtype,
                layout,
                table,
                table_gpu,
                ..
            } => {
                let (cache, layout, scale) = if key {
                    (k, layout.0, *k_scale)
                } else {
                    (v, layout.1, *v_scale)
                };
                if cache.device().is_cpu() {
                    return Ok(None);
                }
                let owned_bt;
                let bt_gpu = match table_gpu {
                    Some(t) if t.device().same_device(cache.device()) => t,
                    Some(t) => {
                        owned_bt = t.to_device(cache.device())?;
                        &owned_bt
                    }
                    None => {
                        owned_bt = Tensor::from_slice(table, table.len(), cache.device())?;
                        &owned_bt
                    }
                };
                layout.gather_tokens(cache, bt_gpu, tokens_gpu, scale, *target_dtype)
            }
        }
    }

    fn rows(&self, at: &At, key: bool) -> Result<Tensor> {
        match (self, at) {
            (Self::Eager(k, v), At::Eager(ids)) => {
                let cache = if key { k } else { v };
                cache.index_select(ids, 2)?.squeeze(0)
            }
            (
                Self::Paged {
                    k,
                    v,
                    k_scale,
                    v_scale,
                    target_dtype,
                    layout,
                    table,
                    table_gpu,
                    ..
                },
                At::Paged {
                    block,
                    offset,
                    tokens,
                },
            ) => {
                let (cache, layout, scale) = if key {
                    (k, layout.0, *k_scale)
                } else {
                    (v, layout.1, *v_scale)
                };
                if !cache.device().is_cpu() {
                    let owned_bt;
                    let bt_gpu = match table_gpu {
                        Some(t) if t.device().same_device(cache.device()) => t,
                        Some(t) => {
                            owned_bt = t.to_device(cache.device())?;
                            &owned_bt
                        }
                        None => {
                            owned_bt = Tensor::from_slice(table, table.len(), cache.device())?;
                            &owned_bt
                        }
                    };
                    if let Some(out) =
                        layout.gather_tokens(cache, bt_gpu, tokens, scale, *target_dtype)?
                    {
                        return Ok(out);
                    }
                }
                layout.rows(cache, block, offset, scale, *target_dtype)
            }
            _ => hanzo_ml::bail!("QSA: tokens placed for one kind of cache, read from another"),
        }
    }
}

/// Merge of two ascending token lists.
fn union(a: &[u32], b: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => {
                out.push(a[i]);
                i += 1;
            }
            std::cmp::Ordering::Greater => {
                out.push(b[j]);
                j += 1;
            }
            std::cmp::Ordering::Equal => {
                out.push(a[i]);
                i += 1;
                j += 1;
            }
        }
    }
    out.extend_from_slice(&a[i..]);
    out.extend_from_slice(&b[j..]);
    out
}

/// Attention of one sequence's queries `q` `[heads, n, head_dim]` over their selections `sel`,
/// as `[heads, n, head_dim]`: the QSA kernel's softmax over exactly the selected tokens, by
/// [`softmax_pv`].
///
/// Consecutive queries attend together while their union stays within [`UNION`] tokens and
/// [`LOGITS`] mask entries, and while its mask keeps at least half of what it scores. Each group
/// gathers the union's rows once, with the `heads / kv_heads` query heads sharing a K/V head
/// folded into its rows, so no K/V row is repeated.
fn sparse(q: &Tensor, sel: &[Vec<u32>], main: &Pair, kv_heads: usize) -> Result<Tensor> {
    let (heads, n, head_dim) = q.dims3()?;
    let fold = heads / kv_heads;
    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        let (mut tokens, mut kept, mut j) = (sel[i].clone(), sel[i].len(), i + 1);
        while j < n {
            let merged = union(&tokens, &sel[j]);
            let rows = j + 1 - i;
            let area = rows * merged.len();
            if merged.len() > UNION || area > LOGITS || area > 2 * (kept + sel[j].len()) {
                break;
            }
            (tokens, kept, j) = (merged, kept + sel[j].len(), j + 1);
        }
        let rows = j - i;
        let width = tokens.len();
        let at = main.at(&tokens)?;
        let (k, v) = (main.keys(&at)?, main.values(&at)?);
        // Single-query decode: every gathered token in `tokens` is selected (all-1s mask), so
        // skip CPU mask allocation/upload and dispatch directly to Metal `sdpa_vector`, DSL
        // Split-KV FlashAttention, CUDA FlashAttention-2, or unmasked `softmax_pv_unmasked`.
        if rows == 1 {
            let y = attend_single_sparse(&q.narrow(1, i, 1)?, &k, &v, heads, kv_heads, head_dim)?;
            out.push(y);
            i = j;
            continue;
        }
        // Metal fused STEEL FlashAttention for multi-row sparse chunks: avoids F32 Q/K/V casts,
        // DRAM-materialized score/probability matrices, and 12-op `softmax_pv` dispatches.
        // Only engage for chunks with enough rows (`rows >= 16`) to fill a STEEL BQ=32 tile;
        // tiny chunks (`rows < 16`) stay faster on `softmax_pv` (or `sdpa_vector` for `rows == 1`).
        #[cfg(feature = "metal")]
        if q.device().is_metal()
            && rows >= 16
            && rows <= width
            && matches!(q.dtype(), DType::BF16 | DType::F16)
            && matches!(head_dim, 32 | 64 | 72 | 80 | 96 | 128 | 256)
        {
            let mask = match q.dtype() {
                DType::BF16 => {
                    let mut m = vec![half::bf16::NEG_INFINITY; rows * width];
                    for (row, s) in m.chunks_exact_mut(width).zip(&sel[i..j]) {
                        let mut c = 0;
                        for &t in s {
                            while tokens[c] != t {
                                c += 1;
                            }
                            row[c] = half::bf16::ZERO;
                        }
                    }
                    Tensor::from_vec(m, (1, 1, rows, width), q.device())?
                }
                DType::F16 => {
                    let mut m = vec![half::f16::NEG_INFINITY; rows * width];
                    for (row, s) in m.chunks_exact_mut(width).zip(&sel[i..j]) {
                        let mut c = 0;
                        for &t in s {
                            while tokens[c] != t {
                                c += 1;
                            }
                            row[c] = half::f16::ZERO;
                        }
                    }
                    Tensor::from_vec(m, (1, 1, rows, width), q.device())?
                }
                _ => unreachable!(),
            }
            .broadcast_as((1, heads, rows, width))?;
            let q_chunk = q.narrow(1, i, rows)?.unsqueeze(0)?.contiguous()?;
            let k1 = k.unsqueeze(0)?.contiguous()?;
            let v1 = v.unsqueeze(0)?.contiguous()?;
            let scale = 1.0f32 / (head_dim as f32).sqrt();
            let y = hanzo_nn::ops::sdpa(&q_chunk, &k1, &v1, Some(&mask), false, scale, 1.0)?
                .squeeze(0)?;
            out.push(y);
            i = j;
            continue;
        }
        let mut mask = vec![0u8; rows * width];
        for (row, s) in mask.chunks_exact_mut(width).zip(&sel[i..j]) {
            let mut c = 0;
            for &t in s {
                while tokens[c] != t {
                    c += 1;
                }
                row[c] = 1;
            }
        }
        // A dropped token scores -1e30 below the rest: exp2 takes it to exactly 0, as -inf would.
        let mask = Tensor::from_vec(mask, (1, rows, width), q.device())?
            .to_dtype(DType::F32)?
            .affine(1e30, -1e30)?
            .repeat((fold, 1, 1))?
            .reshape((fold * rows, width))?;
        let qg = q
            .narrow(1, i, rows)?
            .contiguous()?
            .reshape((kv_heads, fold * rows, head_dim))?;
        let y = softmax_pv(&qg, &k, &v, &mask)?;
        out.push(y.reshape((heads, rows, head_dim))?);
        i = j;
    }
    Tensor::cat(&out, 1)
}

/// Fixed-address device state bound into a single-token CUDA/ROCm decode graph
/// (both `B == 1` dense/sparse and `B > 1` batched dense).
struct GraphDecodeState {
    closes_group: bool,
    sparse_out_width: Option<usize>,
    batch_size: usize,
    table_stride: usize,
    block_size: usize,
    table_gpu: Tensor,
    step_words: Tensor,
    ends_gpu: Option<Tensor>,
    group_cos_sin: Option<(Tensor, Tensor)>,
    batch_prior_tokens: Option<Tensor>,
    batch_group_start_pos: Option<Tensor>,
    batch_close_mask: Option<Tensor>,
}

/// One forward's sequences, as every QSA layer reads them.
pub(crate) struct Batch {
    cfg: Config,
    /// Each sequence's first position in this forward and its real tokens; the rest of its row is
    /// right padding.
    spans: Vec<(usize, usize)>,
    /// Paged: each sequence's block table, and the block size.
    tables: Option<(Vec<Vec<u32>>, usize)>,
    /// Device-resident copy of each sequence's block table (uploaded once per forward for all
    /// QSA layers when running on GPU), used by single-launch `try_qsa_gather_paged_kv`.
    tables_gpu: Option<Vec<Tensor>>,
    /// Packed flat `[B * table_stride]` device block table and `table_stride` for single-launch
    /// batched CUDA QSA sparse decode across all layers.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    packed_table_gpu: Option<(Tensor, usize)>,
    /// Pre-uploaded `[4 * B]` sparse decode control words (`row_meta` + `ctx_lens`) shared across
    /// all QSA layers in eager batched CUDA sparse decode.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    batched_sparse_step_words: Option<Tensor>,
    /// Where each sequence's group-end tokens sit, for reading its compressed keys; present when
    /// some query of the forward sees more than `blocks` groups.
    ends: Option<Vec<At>>,
    /// Fixed-address device control state when running inside a captured CUDA/ROCm decode graph.
    graph_state: Option<GraphDecodeState>,
}

impl Batch {
    /// Returns `true` when QSA handles attention directly via its sparse/dense-prefix path and
    /// therefore never reads the caller's `[seq, past + seq]` causal attention mask.
    pub(crate) fn is_sparse(&self) -> bool {
        self.ends.is_some()
    }
    /// `offsets[b]` is sequence `b`'s first position; `seq` the row length. With `paged` the real
    /// tokens are the slots its mapping does not pad and the tables are its block tables, else
    /// every row is real.
    pub(crate) fn new(
        cfg: Config,
        offsets: &[usize],
        seq: usize,
        paged: Option<&PagedAttentionInputMetadata>,
        dev: &Device,
    ) -> Result<Self> {
        let b_sz = offsets.len();
        let pick = |map: &std::collections::HashMap<hanzo_ml::DeviceLocation, Tensor>| {
            map.get(&dev.location())
                .or_else(|| map.values().next())
                .cloned()
        };
        let (lens, tables) = match paged {
            None => (vec![seq; b_sz], None),
            Some(meta) => {
                // Prefer host-resident slot lengths and block tables plumbed by the inputs
                // processor so `B >= 1` decode and verify steps execute ZERO GPU->CPU stalls.
                let has_row0_cpu = b_sz == 1
                    && meta
                        .full_block_tables_row0_cpu
                        .as_ref()
                        .or(meta.block_tables_row0_cpu.as_ref())
                        .is_some_and(|r| !r.is_empty());
                let lens = if let Some(host_lens) =
                    meta.slot_real_lens_cpu.as_ref().filter(|l| l.len() == b_sz)
                {
                    host_lens.clone()
                } else if seq == 1
                    && meta
                        .decode_tokens_cpu
                        .as_ref()
                        .is_some_and(|toks| toks.len() == b_sz)
                {
                    vec![1; b_sz]
                } else if b_sz == 1 && seq == 1 && has_row0_cpu {
                    vec![1]
                } else {
                    let slots_t = pick(&meta.slot_mappings)
                        .ok_or_else(|| hanzo_ml::Error::msg("QSA: no slot mapping"))?
                        .to_device(&Device::Cpu)?
                        .flatten_all()?;
                    let slots: Vec<i64> = match slots_t.dtype() {
                        DType::I64 => slots_t.to_vec1::<i64>()?,
                        DType::I32 => slots_t
                            .to_vec1::<i32>()?
                            .into_iter()
                            .map(i64::from)
                            .collect(),
                        DType::U32 => slots_t
                            .to_vec1::<u32>()?
                            .into_iter()
                            .map(|v| i64::from(v as i32))
                            .collect(),
                        other => hanzo_ml::bail!("QSA: unexpected slot_mapping dtype {other:?}"),
                    };
                    if slots.len() != b_sz * seq {
                        hanzo_ml::bail!("QSA: {} slots for {b_sz} rows of {seq}", slots.len());
                    }
                    slots
                        .chunks_exact(seq)
                        .map(|row| row.iter().filter(|&&s| s >= 0).count())
                        .collect()
                };
                let tables: Option<(Vec<Vec<u32>>, usize)> = match meta.block_size {
                    Some(size) => {
                        let tables_cpu = meta
                            .full_block_tables_cpu
                            .as_ref()
                            .or(meta.block_tables_cpu.as_ref())
                            .filter(|ts| ts.len() == b_sz && ts.iter().all(|r| !r.is_empty()));
                        let row0_cpu = if b_sz == 1 {
                            meta.full_block_tables_row0_cpu
                                .as_ref()
                                .or(meta.block_tables_row0_cpu.as_ref())
                                .filter(|r| !r.is_empty())
                        } else {
                            None
                        };
                        if let Some(ts) = tables_cpu {
                            Some((ts.as_ref().clone(), size))
                        } else if let Some(row0) = row0_cpu {
                            Some((vec![row0.iter().map(|&x| x as u32).collect()], size))
                        } else if let Some(tables) = meta
                            .full_block_tables
                            .as_ref()
                            .or(meta.block_tables.as_ref())
                            .and_then(pick)
                        {
                            let tables = tables.to_device(&Device::Cpu)?.to_vec2::<u32>()?;
                            // A decode forward repeats each sequence's table once per query row.
                            let per = (tables.len() / b_sz.max(1)).max(1);
                            Some((tables.into_iter().step_by(per).collect(), size))
                        } else if let (Some(indptr), Some(indices)) = (
                            meta.full_paged_kv_indptr
                                .as_ref()
                                .or(meta.paged_kv_indptr.as_ref())
                                .and_then(pick),
                            meta.full_paged_kv_indices
                                .as_ref()
                                .or(meta.paged_kv_indices.as_ref())
                                .and_then(pick),
                        ) {
                            // FlashInfer CUDA decode omits dense `block_tables` (`use_standard_metadata=false`)
                            // and supplies CSR `paged_kv_indptr` + `paged_kv_indices` instead.
                            let indptr_t = indptr.to_device(&Device::Cpu)?;
                            let indptr: Vec<i32> = match indptr_t.dtype() {
                                DType::I32 => indptr_t.to_vec1::<i32>()?,
                                DType::U32 => indptr_t
                                    .to_vec1::<u32>()?
                                    .into_iter()
                                    .map(|v| v as i32)
                                    .collect(),
                                other => hanzo_ml::bail!("QSA: unexpected indptr dtype {other:?}"),
                            };
                            let indices_t = indices.to_device(&Device::Cpu)?;
                            let indices: Vec<i32> = match indices_t.dtype() {
                                DType::I32 => indices_t.to_vec1::<i32>()?,
                                DType::U32 => indices_t
                                    .to_vec1::<u32>()?
                                    .into_iter()
                                    .map(|v| v as i32)
                                    .collect(),
                                other => hanzo_ml::bail!("QSA: unexpected indices dtype {other:?}"),
                            };
                            let rows = indptr.len().saturating_sub(1);
                            if rows < b_sz {
                                hanzo_ml::bail!(
                                    "QSA: paged_kv_indptr has {rows} rows for {b_sz} sequences"
                                );
                            }
                            let per = (rows / b_sz.max(1)).max(1);
                            let mut out = Vec::with_capacity(b_sz);
                            for b in 0..b_sz {
                                let r = b * per;
                                let start = indptr[r].max(0) as usize;
                                let end = indptr[r + 1].max(start as i32) as usize;
                                if end > indices.len() {
                                    hanzo_ml::bail!(
                                        "QSA: paged_kv_indptr slice {start}..{end} exceeds indices len {}",
                                        indices.len()
                                    );
                                }
                                out.push(indices[start..end].iter().map(|&x| x as u32).collect());
                            }
                            Some((out, size))
                        } else {
                            None
                        }
                    }
                    None => None,
                };
                (lens, tables)
            }
        };
        let spans: Vec<(usize, usize)> = offsets.iter().copied().zip(lens).collect();
        // A query at `p` drops a group once it sees more than `blocks`: from `p = width` on.
        let sparse = spans.iter().any(|&(a, n)| a + n > cfg.width());
        let needs_prior = spans.iter().any(|&(a, n)| {
            let p = a % cfg.ratio;
            p != 0 && p + n >= cfg.ratio
        });
        let ends = if sparse {
            let ends = spans
                .iter()
                .enumerate()
                .map(|(b, &(a, n))| {
                    let ends: Vec<u32> = (1..=(a + n) / cfg.ratio)
                        .map(|j| (j * cfg.ratio - 1) as u32)
                        .collect();
                    match (paged, &tables) {
                        (None, _) => At::new(&ends, None, dev),
                        (Some(_), Some((t, size))) => At::new(&ends, Some((&t[b], *size)), dev),
                        (Some(_), None) => {
                            hanzo_ml::bail!("QSA: a paged forward without block tables")
                        }
                    }
                })
                .collect::<Result<Vec<_>>>()?;
            Some(ends)
        } else {
            None
        };
        // Only materialize GPU block-table views when QSA will actually gather paged rows
        // (sparse attention or group-closing prior-key read). Dense non-closing decode never
        // touches `tables_gpu`, saving `B` HtoD uploads per step; when standard GPU `block_tables`
        // are already resident, slice zero-copy 1D views instead of re-uploading from host.
        let mut packed_table_gpu: Option<(Tensor, usize)> = None;
        let tables_gpu = if !dev.is_cpu() && (sparse || needs_prior) {
            let existing_gpu_bt = paged
                .and_then(|meta| {
                    meta.full_block_tables
                        .as_ref()
                        .or(meta.block_tables.as_ref())
                        .and_then(pick)
                })
                .filter(|t| {
                    t.device().same_device(dev)
                        && t.dtype() == DType::U32
                        && t.rank() == 2
                        && t.dim(0).unwrap_or(0) >= b_sz
                });
            if let Some(bt_gpu) = existing_gpu_bt {
                let rows = bt_gpu.dim(0)?;
                let stride = bt_gpu.dim(1)?;
                let per = (rows / b_sz.max(1)).max(1);
                if per == 1 && rows == b_sz && stride > 0 {
                    packed_table_gpu =
                        Some((bt_gpu.contiguous()?.reshape((b_sz * stride,))?, stride));
                }
                let mut views = Vec::with_capacity(b_sz);
                for b in 0..b_sz {
                    views.push(bt_gpu.narrow(0, b * per, 1)?.squeeze(0)?);
                }
                Some(views)
            } else {
                match &tables {
                    Some((ts, _)) if !ts.is_empty() => {
                        // Pack all B block tables into one HtoD upload and slice zero-copy rows.
                        let max_len = ts.iter().map(Vec::len).max().unwrap_or(0);
                        if max_len == 0 {
                            None
                        } else if ts.len() == 1 {
                            Some(vec![Tensor::from_slice(&ts[0], ts[0].len(), dev)?])
                        } else {
                            let mut packed = vec![0u32; ts.len() * max_len];
                            for (b, row) in ts.iter().enumerate() {
                                packed[b * max_len..b * max_len + row.len()].copy_from_slice(row);
                            }
                            let packed_t = Tensor::from_vec(packed, (ts.len(), max_len), dev)?;
                            packed_table_gpu =
                                Some((packed_t.reshape((ts.len() * max_len,))?, max_len));
                            let mut views = Vec::with_capacity(ts.len());
                            for (b, row) in ts.iter().enumerate() {
                                views.push(packed_t.narrow(0, b, 1)?.squeeze(0)?.narrow(
                                    0,
                                    0,
                                    row.len(),
                                )?);
                            }
                            Some(views)
                        }
                    }
                    _ => None,
                }
            }
        } else {
            None
        };
        let batched_sparse_step_words = if sparse
            && b_sz > 1
            && seq == 1
            && dev.is_cuda()
            && packed_table_gpu.is_some()
            && spans.iter().all(|&(_, n)| n == 1)
        {
            let words = decode_graph_batched_sparse_step_words(cfg, offsets);
            Some(Tensor::from_vec(words, (b_sz * 4,), dev)?)
        } else {
            None
        };
        Ok(Self {
            cfg,
            spans,
            tables,
            tables_gpu,
            packed_table_gpu,
            batched_sparse_step_words,
            ends,
            graph_state: None,
        })
    }

    /// Single-token dense non-closing decode batch for a captured CUDA/ROCm decode graph when no
    /// [`QsaDecodeGraphMetadata`] is attached.
    pub(crate) fn decode_single_graph(cfg: Config, offset: usize) -> Self {
        Self {
            cfg,
            spans: vec![(offset, 1)],
            tables: None,
            tables_gpu: None,
            packed_table_gpu: None,
            batched_sparse_step_words: None,
            ends: None,
            graph_state: None,
        }
    }

    /// Single-token decode batch bound to fixed-address CUDA/ROCm decode-graph buffers,
    /// supporting dense, group-closing, and long-context sparse QSA steps with zero host syncs.
    pub(crate) fn decode_single_graph_with_meta(
        cfg: Config,
        offset: usize,
        meta: &QsaDecodeGraphMetadata,
        block_size: usize,
        dev: &Device,
        group_cos_sin: Option<(Tensor, Tensor)>,
    ) -> Result<Self> {
        let pick = |map: &std::collections::HashMap<hanzo_ml::DeviceLocation, Tensor>| {
            map.get(&dev.location())
                .or_else(|| map.values().next())
                .cloned()
        };
        let table_gpu = pick(&meta.block_table)
            .ok_or_else(|| hanzo_ml::Error::msg("QSA graph decode: missing device block table"))?;
        let step_words = pick(&meta.step_words)
            .ok_or_else(|| hanzo_ml::Error::msg("QSA graph decode: missing step_words buffer"))?;
        let ends_gpu = match &meta.ends {
            Some(map) => Some(pick(map).ok_or_else(|| {
                hanzo_ml::Error::msg("QSA graph decode: missing sparse ends buffer")
            })?),
            None => None,
        };
        Ok(Self {
            cfg,
            spans: vec![(offset, 1)],
            tables: None,
            tables_gpu: None,
            packed_table_gpu: None,
            batched_sparse_step_words: None,
            ends: None,
            graph_state: Some(GraphDecodeState {
                closes_group: meta.closes_group,
                sparse_out_width: meta.sparse_out_width,
                batch_size: 1,
                table_stride: meta.block_table_stride,
                block_size,
                table_gpu,
                step_words,
                ends_gpu,
                group_cos_sin,
                batch_prior_tokens: None,
                batch_group_start_pos: None,
                batch_close_mask: None,
            }),
        })
    }

    /// Batched (`B > 1`) single-token decode batch bound to fixed-address CUDA decode-graph
    /// buffers, supporting both dense batches (`sparse_out_width = None`) and long-context
    /// sparse/mixed batches (`sparse_out_width = Some(cap_groups)`) with arbitrary per-sequence
    /// group-closing phases in ONE captured graph per `(B, bucket)`.
    pub(crate) fn decode_batched_graph_with_meta(
        cfg: Config,
        offsets: &[usize],
        meta: &QsaDecodeGraphMetadata,
        block_size: usize,
        dev: &Device,
        group_cos_sin: Option<(Tensor, Tensor)>,
    ) -> Result<Self> {
        let b_sz = offsets.len();
        if meta.batch_size != b_sz {
            hanzo_ml::bail!(
                "QSA batched graph decode mismatch: meta batch={} vs offsets={b_sz}",
                meta.batch_size
            );
        }
        let pick = |map: &std::collections::HashMap<hanzo_ml::DeviceLocation, Tensor>| {
            map.get(&dev.location())
                .or_else(|| map.values().next())
                .cloned()
        };
        let table_gpu = pick(&meta.block_table).ok_or_else(|| {
            hanzo_ml::Error::msg("QSA batched graph decode: missing device block table")
        })?;
        let batch_prior_tokens =
            meta.batch_prior_tokens
                .as_ref()
                .and_then(pick)
                .ok_or_else(|| {
                    hanzo_ml::Error::msg("QSA batched graph decode: missing batch_prior_tokens")
                })?;
        let batch_group_start_pos = meta
            .batch_group_start_pos
            .as_ref()
            .and_then(pick)
            .ok_or_else(|| {
                hanzo_ml::Error::msg("QSA batched graph decode: missing batch_group_start_pos")
            })?;
        let batch_close_mask = meta
            .batch_close_mask
            .as_ref()
            .and_then(pick)
            .ok_or_else(|| {
                hanzo_ml::Error::msg("QSA batched graph decode: missing batch_close_mask")
            })?;
        let step_words = if meta.sparse_out_width.is_some() {
            pick(&meta.step_words).ok_or_else(|| {
                hanzo_ml::Error::msg("QSA batched sparse graph decode: missing step_words buffer")
            })?
        } else {
            batch_group_start_pos.clone()
        };
        Ok(Self {
            cfg,
            spans: offsets.iter().map(|&o| (o, 1)).collect(),
            tables: None,
            tables_gpu: None,
            packed_table_gpu: None,
            batched_sparse_step_words: None,
            ends: None,
            graph_state: Some(GraphDecodeState {
                closes_group: true,
                sparse_out_width: meta.sparse_out_width,
                batch_size: b_sz,
                table_stride: meta.block_table_stride,
                block_size,
                table_gpu,
                step_words,
                ends_gpu: None,
                group_cos_sin,
                batch_prior_tokens: Some(batch_prior_tokens),
                batch_group_start_pos: Some(batch_group_start_pos),
                batch_close_mask: Some(batch_close_mask),
            }),
        })
    }

    /// Sequence `b`'s pair of a cache entry: paged when the forward is, else from `eager`.
    fn pair<'a>(
        &'a self,
        b: usize,
        eager: &KvCache,
        paged: Option<&'a (Tensor, Tensor)>,
        scales: (Option<&'a Tensor>, Option<&'a Tensor>),
        target_dtype: Option<DType>,
    ) -> Result<Pair<'a>> {
        if let (Some(cache), Some(gs)) = (paged, &self.graph_state) {
            return Pair::paged_with_scales(
                cache,
                scales,
                target_dtype,
                &[],
                Some(&gs.table_gpu),
                gs.block_size,
            );
        }
        match (paged, &self.tables) {
            (Some(cache), Some((tables, size))) => Pair::paged_with_scales(
                cache,
                scales,
                target_dtype,
                &tables[b],
                self.tables_gpu.as_ref().and_then(|v| v.get(b)),
                *size,
            ),
            (None, _) => Pair::eager(eager, b),
            (Some(_), None) => hanzo_ml::bail!("QSA: a paged cache without block tables"),
        }
    }
}

/// A layer's paged K/V entry, its paged index entry, and the forward's metadata.
pub(crate) type Paged<'a> = (
    &'a (Tensor, Tensor),
    &'a (Tensor, Tensor),
    &'a PagedAttentionInputMetadata,
);

/// One attention layer's caches in a forward.
pub(crate) struct Store<'a> {
    /// The eager K/V, which the paged path leaves alone.
    pub kv: &'a mut KvCache,
    /// The eager index.
    pub index: &'a mut KvCache,
    pub paged: Option<Paged<'a>>,
}

/// Zero-sync single-launch batched paged QSA sparse+dense decode on CUDA:
/// 1. `qsa_batched_paged_index_score_cuda`: fused paged index scoring directly from `index.0`
///    (zero intermediate `kc` gather buffer; skips dense sequences `visible_g <= cfg.blocks`).
/// 2. `try_qsa_topk_expand`: deterministic on-GPU radix top-`cfg.blocks` group selection `[B, blocks]`.
/// 3. `try_qsa_sparse_decode_batched_cuda`: fused paged sparse+dense GQA decode attention `[B, 1, H*D]`.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn try_run_batched_sparse_decode_cuda(
    q: &Tensor,
    iq: &Tensor,
    main: &(Tensor, Tensor),
    main_scales: (Option<&Tensor>, Option<&Tensor>),
    index: &(Tensor, Tensor),
    index_scales: (Option<&Tensor>, Option<&Tensor>),
    table_gpu: &Tensor,
    row_meta: &Tensor,
    ctx_lens: &Tensor,
    block_size: usize,
    table_stride: usize,
    cap_groups: usize,
    cfg: &Config,
) -> Result<Option<Tensor>> {
    if !q.device().is_cuda() || cap_groups == 0 || block_size == 0 || table_stride == 0 {
        return Ok(None);
    }
    let b_sz = q.dim(0)?;
    let (idx_is_hnd, idx_x_vec) = match Layout::of(&index.0, &index.1)? {
        (Layout::Key, Layout::Value) => {
            let (_, _, _, _, x_vec) = index.0.dims5()?;
            (false, x_vec)
        }
        (Layout::Hnd, Layout::Hnd) => (true, 1usize),
        _ => return Ok(None),
    };
    let main_paged_layout = match Layout::of(&main.0, &main.1)? {
        (Layout::Key, Layout::Value) => {
            let (_, _, _, _, x_vec) = main.0.dims5()?;
            if main.0.dtype() == DType::F8E4M3 {
                crate::cuda::qsa::QsaCudaPagedLayout::StandardFp8 { x_vec }
            } else {
                crate::cuda::qsa::QsaCudaPagedLayout::Standard { x_vec }
            }
        }
        (Layout::Hnd, Layout::Hnd) => crate::cuda::qsa::QsaCudaPagedLayout::Hnd,
        _ => return Ok(None),
    };
    let iq_3d = iq.reshape((b_sz, cfg.heads, cfg.dim))?;
    let scores_gpu = crate::cuda::qsa::qsa_batched_paged_index_score_cuda(
        &iq_3d,
        &index.0,
        index_scales.0,
        table_gpu,
        ctx_lens,
        cap_groups,
        cfg.ratio,
        cfg.blocks,
        block_size,
        table_stride,
        idx_x_vec,
        idx_is_hnd,
    )?;
    let Some(top_groups) = hanzo_ml::dflash2_qsa::try_qsa_topk_expand(
        &scores_gpu,
        row_meta,
        cfg.blocks,
        1,
        cfg.blocks,
    )?
    else {
        return Ok(None);
    };
    crate::cuda::qsa::try_qsa_sparse_decode_batched_cuda(
        q,
        &main.0,
        &main.1,
        &top_groups,
        table_gpu,
        ctx_lens,
        main_paged_layout,
        block_size,
        table_stride,
        main_scales.0,
        main_scales.1,
        cfg.ratio,
    )
}

/// One QSA attention layer on `u` `[B, S, hidden]`: `attn`'s projections and output around
/// attention restricted to `indexer`'s selections, as `attn.forward` returns it.
#[allow(dead_code)]
pub(crate) fn forward(
    attn: &GatedFullAttention,
    indexer: &Indexer,
    u: &Tensor,
    mask: &AttentionMask,
    cos_sin: &(Tensor, Tensor),
    batch: &Batch,
    store: Store<'_>,
) -> Result<Tensor> {
    forward_with_deltas(attn, indexer, u, mask, cos_sin, batch, store, 0, &[])
}

/// [`forward`] with optional per-batch-row [`hanzo_quant::CompressedDeltaBundle`] residuals on
/// `self_attn.{q_proj, k_proj, v_proj, o_proj}` (zero overhead when inactive).
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_with_deltas(
    attn: &GatedFullAttention,
    indexer: &Indexer,
    u: &Tensor,
    mask: &AttentionMask,
    cos_sin: &(Tensor, Tensor),
    batch: &Batch,
    store: Store<'_>,
    layer_idx: usize,
    deltas: &[crate::models::zen7_adapters::RowDeltaStack],
) -> Result<Tensor> {
    let (b_sz, seq, _) = u.dims3()?;
    if !indexer.cfg.compatible_with(&batch.cfg) || batch.spans.len() != b_sz {
        hanzo_ml::bail!("QSA: a forward of {b_sz} rows read with another batch");
    }
    let cfg = batch.cfg;
    let (q, k, v, gate) = attn.project_with_deltas(u, cos_sin, layer_idx, deltas)?;
    let (main_paged, index_paged, meta) = match store.paged {
        Some((main, index, meta)) => (Some(main), Some(index), Some(meta)),
        None => (None, None, None),
    };

    // Fast graph-capture-safe single-token decode path (B==1 dense/group-closing/sparse,
    // and B>1 unified batched dense/sparse/mixed with arbitrary per-sequence group-closing phases):
    // reads every per-step parameter from fixed-address device buffers with zero host syncs,
    // zero `Tensor::from_vec`, and fixed tensor shapes.
    if let Some(gs) = batch.graph_state.as_ref() {
        crate::models::zen7_telemetry::record_qsa_decode_graph_step();
        let (Some(main), Some(index), Some(meta)) = (main_paged, index_paged, meta) else {
            hanzo_ml::bail!("QSA graph decode requires paged KV and index caches");
        };
        if gs.batch_size > 1 {
            let cap_groups_opt = gs.sparse_out_width;
            let (iq_opt, raw) = if cap_groups_opt.is_some() {
                let (iq, raw) = indexer.project(u, cos_sin)?;
                (Some(iq), raw)
            } else {
                (None, indexer.k.forward(u)?)
            };
            let raw = raw.to_dtype(k.dtype())?;
            let close_mask = gs.batch_close_mask.as_ref().ok_or_else(|| {
                hanzo_ml::Error::msg("QSA batched graph decode: missing close_mask")
            })?;
            let keys = if cfg.ratio > 1 {
                let prior_tokens = gs.batch_prior_tokens.as_ref().ok_or_else(|| {
                    hanzo_ml::Error::msg("QSA batched graph decode: missing prior_tokens")
                })?;
                let is_hnd = match Layout::of(&index.0, &index.1)? {
                    (Layout::Key, Layout::Value) => false,
                    (Layout::Hnd, Layout::Hnd) => true,
                    other => {
                        hanzo_ml::bail!(
                            "QSA batched graph decode does not support packed U32 index layout {other:?}; fall back to eager decode"
                        );
                    }
                };
                #[cfg(feature = "rocm")]
                let prior = if index.1.device().is_rocm() {
                    crate::rocm::qsa::qsa_gather_batched_index_values_rocm(
                        &index.1,
                        indexer.kv_scales().1,
                        &gs.table_gpu,
                        prior_tokens,
                        close_mask,
                        cfg.dim,
                        gs.block_size,
                        gs.table_stride,
                        is_hnd,
                        raw.dtype(),
                    )?
                } else {
                    crate::cuda::qsa::qsa_gather_batched_index_values_cuda(
                        &index.1,
                        indexer.kv_scales().1,
                        &gs.table_gpu,
                        prior_tokens,
                        close_mask,
                        cfg.dim,
                        gs.block_size,
                        gs.table_stride,
                        is_hnd,
                        raw.dtype(),
                    )?
                };
                #[cfg(not(feature = "rocm"))]
                let prior = crate::cuda::qsa::qsa_gather_batched_index_values_cuda(
                    &index.1,
                    indexer.kv_scales().1,
                    &gs.table_gpu,
                    prior_tokens,
                    close_mask,
                    cfg.dim,
                    gs.block_size,
                    gs.table_stride,
                    is_hnd,
                    raw.dtype(),
                )?;
                Tensor::cat(&[&prior, &raw], 1)?.reshape((b_sz * cfg.ratio, cfg.dim))?
            } else {
                raw.reshape((b_sz, cfg.dim))?
            };
            let group_cos_sin = match &gs.group_cos_sin {
                Some((cos, sin))
                    if cos.device().same_device(raw.device()) && cos.dtype() == raw.dtype() =>
                {
                    (cos.clone(), sin.clone())
                }
                _ => {
                    let gpos = gs.batch_group_start_pos.as_ref().ok_or_else(|| {
                        hanzo_ml::Error::msg("QSA batched graph decode: missing group_start_pos")
                    })?;
                    let p = gpos.reshape((1, 1, b_sz))?;
                    let planes = Tensor::cat(&[&p, &p, &p], 0)?;
                    attn.rotary_cos_sin(&planes, raw.dtype())?
                }
            };
            let compressed = indexer.compress(&keys, &group_cos_sin)?.unsqueeze(1)?;
            let mask_col = close_mask
                .reshape((b_sz, 1, 1))?
                .to_dtype(compressed.dtype())?;
            let closed = compressed.broadcast_mul(&mask_col)?;
            let write_dtype = match index.0.dtype() {
                DType::F8E4M3 | DType::U32 => raw.dtype(),
                other => other,
            };
            let idx_rows = |t: &Tensor| t.reshape((b_sz, 1, cfg.dim))?.to_dtype(write_dtype);
            indexer.write_paged(&idx_rows(&closed)?, &idx_rows(&raw)?, index, meta)?;
            let Some(cap_groups) = cap_groups_opt else {
                let y = attn.attend(&q, &k, &v, mask, store.kv, Some((main.clone(), meta)))?;
                return attn.output_with_deltas(&y, &gate, u.dtype(), layer_idx, deltas);
            };
            if attn.stateless() {
                hanzo_ml::bail!(
                    "training attends densely: the context must fit the indexer budget"
                );
            }
            let (_heads, kv_heads, head_dim) = attn.heads();
            let kv_rows = |t: &Tensor| t.transpose(1, 2)?.reshape((b_sz, kv_heads, head_dim));
            attn.write_paged(&kv_rows(&k)?, &kv_rows(&v)?, main, meta)?;
            #[cfg(feature = "cuda")]
            {
                let iq = iq_opt.as_ref().ok_or_else(|| {
                    hanzo_ml::Error::msg("QSA batched sparse graph decode: missing indexer queries")
                })?;
                let row_meta = gs.step_words.narrow(0, 0, b_sz * 3)?;
                let ctx_lens = gs.step_words.narrow(0, b_sz * 3, b_sz)?;
                let y_out = try_run_batched_sparse_decode_cuda(
                    &q,
                    iq,
                    main,
                    attn.kv_scales(),
                    index,
                    indexer.kv_scales(),
                    &gs.table_gpu,
                    &row_meta,
                    &ctx_lens,
                    gs.block_size,
                    gs.table_stride,
                    cap_groups,
                    &cfg,
                )?
                .ok_or_else(|| {
                    hanzo_ml::Error::msg(
                        "QSA batched sparse graph decode: CUDA sparse decode kernel unavailable",
                    )
                })?;
                return attn.output_with_deltas(&y_out, &gate, u.dtype(), layer_idx, deltas);
            }
            #[cfg(not(feature = "cuda"))]
            {
                let _ = (cap_groups, iq_opt);
                hanzo_ml::bail!("QSA batched sparse graph decode requires the cuda feature");
            }
        }
        let is_sparse = gs.sparse_out_width.is_some();
        let (iq_opt, raw) = if is_sparse {
            let (iq, raw) = indexer.project(u, cos_sin)?;
            (Some(iq), raw)
        } else {
            (None, indexer.k.forward(u)?)
        };
        let raw = raw.to_dtype(k.dtype())?;
        let index_pair = batch.pair(
            0,
            store.index,
            Some(index),
            indexer.kv_scales(),
            Some(raw.dtype()),
        )?;
        let closed = if gs.closes_group {
            let raw_2d = raw.get(0)?;
            let keys = if cfg.ratio > 1 {
                let prior_tokens = gs.step_words.narrow(0, 3, cfg.ratio - 1)?;
                let prior = index_pair
                    .try_rows_by_tokens(&prior_tokens, false)?
                    .ok_or_else(|| {
                        hanzo_ml::Error::msg(
                            "QSA graph decode: paged index prior gather unavailable",
                        )
                    })?
                    .squeeze(0)?;
                Tensor::cat(&[&prior, &raw_2d], 0)?
            } else {
                raw_2d
            };
            let group_cos_sin = match &gs.group_cos_sin {
                Some((cos, sin))
                    if cos.device().same_device(raw.device()) && cos.dtype() == raw.dtype() =>
                {
                    (cos.clone(), sin.clone())
                }
                _ => {
                    let p = gs.step_words.narrow(0, 3, 1)?.reshape((1, 1, 1))?;
                    let planes = Tensor::cat(&[&p, &p, &p], 0)?;
                    attn.rotary_cos_sin(&planes, raw.dtype())?
                }
            };
            indexer.compress(&keys, &group_cos_sin)?.unsqueeze(0)?
        } else {
            Tensor::zeros((1, 1, cfg.dim), raw.dtype(), raw.device())?
        };
        let write_dtype = match index.0.dtype() {
            DType::F8E4M3 | DType::U32 => raw.dtype(),
            other => other,
        };
        let idx_rows = |t: &Tensor| t.reshape((1, 1, cfg.dim))?.to_dtype(write_dtype);
        indexer.write_paged(&idx_rows(&closed)?, &idx_rows(&raw)?, index, meta)?;

        let Some(out_width) = gs.sparse_out_width else {
            let y = attn.attend(&q, &k, &v, mask, store.kv, Some((main.clone(), meta)))?;
            return attn.output_with_deltas(&y, &gate, u.dtype(), layer_idx, deltas);
        };

        if attn.stateless() {
            hanzo_ml::bail!("training attends densely: the context must fit the indexer budget");
        }
        let (heads, kv_heads, head_dim) = attn.heads();
        let kv_rows = |t: &Tensor| t.transpose(1, 2)?.reshape((1, kv_heads, head_dim));
        attn.write_paged(&kv_rows(&k)?, &kv_rows(&v)?, main, meta)?;

        let ends_gpu = gs
            .ends_gpu
            .as_ref()
            .ok_or_else(|| hanzo_ml::Error::msg("QSA graph decode: missing sparse ends buffer"))?;
        let kc = index_pair
            .try_rows_by_tokens(ends_gpu, true)?
            .ok_or_else(|| {
                hanzo_ml::Error::msg("QSA graph decode: paged index kc gather unavailable")
            })?
            .squeeze(0)?;
        let iq = iq_opt
            .as_ref()
            .ok_or_else(|| hanzo_ml::Error::msg("QSA graph decode: missing indexer queries"))?;
        let iq1 = iq.get(0)?;
        let s_gpu = scores(&iq1, &kc)?;
        let meta_t = gs.step_words.narrow(0, 0, 3)?;
        let tokens_gpu = hanzo_ml::dflash2_qsa::try_qsa_topk_expand(
            &s_gpu, &meta_t, cfg.blocks, cfg.ratio, out_width,
        )?
        .ok_or_else(|| hanzo_ml::Error::msg("QSA graph decode: topk_expand DSL unavailable"))?;
        let tokens_1d = tokens_gpu.squeeze(0)?;
        let main_pair = batch.pair(0, store.kv, Some(main), attn.kv_scales(), Some(q.dtype()))?;
        let k_sel = main_pair
            .try_rows_by_tokens(&tokens_1d, true)?
            .ok_or_else(|| hanzo_ml::Error::msg("QSA graph decode: paged K gather unavailable"))?;
        let v_sel = main_pair
            .try_rows_by_tokens(&tokens_1d, false)?
            .ok_or_else(|| hanzo_ml::Error::msg("QSA graph decode: paged V gather unavailable"))?;
        let q_seq = q.get(0)?;
        let y = attend_single_sparse(&q_seq, &k_sel, &v_sel, heads, kv_heads, head_dim)?;
        let y_out = y.transpose(0, 1)?.reshape((1, 1, heads * head_dim))?;
        return attn.output_with_deltas(&y_out, &gate, u.dtype(), layer_idx, deltas);
    }

    // When `batch.ends.is_none()` (context <= indexer_budget), QSA takes the dense attention arm
    // and never reads `iq`; skip `indexer.q` projection, q_norm, and RoPE (10 layers/token).
    let (iq_opt, raw) = if batch.ends.is_some() {
        let (iq, raw) = indexer.project(u, cos_sin)?;
        (Some(iq), raw)
    } else {
        (None, indexer.k.forward(u)?)
    };
    // Raw keys in the attention dtype, as the index cache holds them: an open group's head read
    // back from the cache and the keys that close it then pool at one precision whatever the
    // projection returned (a quantized prefill GEMM and the decode matvec differ in dtype).
    let raw = raw.to_dtype(k.dtype())?;

    // The index rows of every sequence's chunk, written before anything reads them.
    let mut closed = Vec::with_capacity(b_sz);
    for (b, &(a, n)) in batch.spans.iter().enumerate() {
        let p = a % cfg.ratio;
        let prior = if p == 0 || p + n < cfg.ratio {
            None
        } else {
            let index = batch.pair(
                b,
                store.index,
                index_paged,
                indexer.kv_scales(),
                Some(raw.dtype()),
            )?;
            let tokens: Vec<u32> = (a - p..a).map(|t| t as u32).collect();
            Some(index.values(&index.at(&tokens)?)?.squeeze(0)?)
        };
        let raw = raw.get(b)?.narrow(0, 0, n)?;
        closed.push(indexer.closed(attn, &raw, prior.as_ref(), a, seq)?);
    }
    let closed = Tensor::stack(&closed, 0)?;
    match (index_paged, meta) {
        (Some(index), Some(meta)) => {
            // `reshape_and_cache` accepts f16/bf16/f32 inputs and quantizes to F8E4M3 inside the
            // kernel using the indexer's own scales; only cast when the cache is unquantized.
            let write_dtype = match index.0.dtype() {
                DType::F8E4M3 | DType::U32 => raw.dtype(),
                other => other,
            };
            let rows = |t: &Tensor| t.reshape((b_sz * seq, 1, cfg.dim))?.to_dtype(write_dtype);
            indexer.write_paged(&rows(&closed)?, &rows(&raw)?, index, meta)?
        }
        _ if attn.stateless() => {}
        _ => {
            store
                .index
                .append(&closed.unsqueeze(1)?, &raw.unsqueeze(1)?)?;
        }
    }

    let Some(ends) = batch.ends.as_ref() else {
        let paged = main_paged.zip(meta).map(|(c, m)| (c.clone(), m));
        let y = attn.attend(&q, &k, &v, mask, store.kv, paged)?;
        return attn.output_with_deltas(&y, &gate, u.dtype(), layer_idx, deltas);
    };

    if attn.stateless() {
        hanzo_ml::bail!("training attends densely: the context must fit the indexer budget");
    }
    let (heads, kv_heads, head_dim) = attn.heads();
    match (main_paged, meta) {
        (Some(main), Some(meta)) => {
            // `[B, heads, S, dim]` as the slot mapping's `[B·S, heads, dim]` rows.
            let rows = |t: &Tensor| t.transpose(1, 2)?.reshape((b_sz * seq, kv_heads, head_dim));
            attn.write_paged(&rows(&k)?, &rows(&v)?, main, meta)?
        }
        _ => {
            store.kv.append(&k, &v)?;
        }
    }
    // Single-launch batched GPU QSA sparse+dense decode for eager `B > 1, seq == 1` on CUDA
    // with paged KV caches (eliminates serial per-sequence host loop even outside CUDA graphs).
    #[cfg(feature = "cuda")]
    if b_sz > 1
        && seq == 1
        && q.device().is_cuda()
        && crate::cuda::qsa::qsa_cuda_batched_decode_enabled()
    {
        if let (
            Some(main),
            Some(index),
            Some(iq),
            Some((table_gpu, table_stride)),
            Some(step_words),
            Some((_, block_size)),
        ) = (
            main_paged,
            index_paged,
            iq_opt.as_ref(),
            batch.packed_table_gpu.as_ref(),
            batch.batched_sparse_step_words.as_ref(),
            batch.tables.as_ref(),
        ) {
            let cap_groups = batch
                .spans
                .iter()
                .map(|&(a, _)| cfg.visible(a))
                .max()
                .unwrap_or(0);
            let row_meta = step_words.narrow(0, 0, b_sz * 3)?;
            let ctx_lens = step_words.narrow(0, b_sz * 3, b_sz)?;
            if let Some(y_out) = try_run_batched_sparse_decode_cuda(
                &q,
                iq,
                main,
                attn.kv_scales(),
                index,
                indexer.kv_scales(),
                table_gpu,
                &row_meta,
                &ctx_lens,
                *block_size,
                *table_stride,
                cap_groups,
                &cfg,
            )? {
                return attn.output_with_deltas(&y_out, &gate, u.dtype(), layer_idx, deltas);
            }
        }
    }
    let mut ys = Vec::with_capacity(b_sz);
    for (b, &(a, n)) in batch.spans.iter().enumerate() {
        let kc = if (a + n) / cfg.ratio == 0 {
            Tensor::zeros((0, cfg.dim), raw.dtype(), raw.device())?
        } else {
            let index = batch.pair(
                b,
                store.index,
                index_paged,
                indexer.kv_scales(),
                Some(raw.dtype()),
            )?;
            index.keys(&ends[b].to_device(q.device())?)?.squeeze(0)?
        };
        let iq = iq_opt
            .as_ref()
            .ok_or_else(|| hanzo_ml::Error::msg("QSA: missing indexer queries"))?;
        let main = batch.pair(b, store.kv, main_paged, attn.kv_scales(), Some(q.dtype()))?;
        let q_seq = q.get(b)?.narrow(1, 0, n)?;
        // Zero-sync single-token GPU sparse decode: score -> radix top-k+expand -> paged/eager
        // KV gather -> fused unmasked attention without ANY GPU->CPU synchronization.
        let mut gpu_decoded = None;
        if n == 1 && !q.device().is_cpu() {
            let visible_g = cfg.visible(a).min(kc.dim(0)?);
            if visible_g > cfg.blocks {
                let tail_start = cfg.visible(a) * cfg.ratio;
                let tail_len = (a + 1).saturating_sub(tail_start);
                let out_width = cfg.blocks * cfg.ratio + tail_len;
                let iq1 = iq.get(b)?.narrow(0, 0, 1)?;
                let s_gpu = scores(&iq1, &kc.narrow(0, 0, visible_g)?)?;
                let meta_t = Tensor::from_vec(
                    vec![visible_g as u32, tail_start as u32, tail_len as u32],
                    (3,),
                    q.device(),
                )?;
                if let Some(tokens_gpu) = hanzo_ml::dflash2_qsa::try_qsa_topk_expand(
                    &s_gpu, &meta_t, cfg.blocks, cfg.ratio, out_width,
                )? {
                    let tokens_1d = tokens_gpu.squeeze(0)?;
                    if let (Some(k_sel), Some(v_sel)) = (
                        main.try_rows_by_tokens(&tokens_1d, true)?,
                        main.try_rows_by_tokens(&tokens_1d, false)?,
                    ) {
                        gpu_decoded = Some(attend_single_sparse(
                            &q_seq, &k_sel, &v_sel, heads, kv_heads, head_dim,
                        )?);
                    }
                }
            }
        }
        #[cfg(feature = "rocm")]
        let gpu_decoded = match gpu_decoded {
            Some(y) => Some(y),
            None if n > 1 && q.device().is_rocm() => {
                let iq_seq = iq.get(b)?.narrow(0, 0, n)?;
                try_sparse_prefill_rocm(&q_seq, &iq_seq, &kc, &main, a, &cfg)?
            }
            None => None,
        };
        let y = match gpu_decoded {
            Some(y) => y,
            None => {
                // Queries at positions `p < cfg.width()` see at most `cfg.blocks` groups, so
                // their QSA selection is 100% standard causal dense attention (`0..=p`). Split
                // that dense prefix off on ALL GPUs instead of running CPU `select()` + union/mask.
                let dense_prefix_out: Option<(usize, Tensor)> = if n > 1
                    && a < cfg.width()
                    && !q.device().is_cpu()
                {
                    #[cfg(feature = "cuda")]
                    let cuda_disabled =
                        q.device().is_cuda() && !crate::cuda::qsa::qsa_cuda_prefill_enabled();
                    #[cfg(not(feature = "cuda"))]
                    let cuda_disabled = false;
                    if cuda_disabled {
                        None
                    } else {
                        let dense_n = (cfg.width() - a).min(n);
                        try_dense_prefix_gpu(&q_seq, &main, a, dense_n, heads, kv_heads, head_dim)?
                            .map(|y| (dense_n, y))
                    }
                } else {
                    None
                };
                match dense_prefix_out {
                    Some((dense_n, y_dense)) if dense_n == n => y_dense,
                    Some((dense_n, y_dense)) => {
                        let sparse_n = n - dense_n;
                        let q_sparse = q_seq.narrow(1, dense_n, sparse_n)?;
                        let iq_sparse = iq.get(b)?.narrow(0, dense_n, sparse_n)?;
                        let mut gpu_sparse: Option<Tensor> = None;
                        #[cfg(feature = "cuda")]
                        if gpu_sparse.is_none() {
                            gpu_sparse = try_sparse_prefill_cuda(
                                &q_sparse,
                                &iq_sparse,
                                &kc,
                                &main,
                                a + dense_n,
                                &cfg,
                            )?;
                        }
                        if gpu_sparse.is_none() {
                            gpu_sparse = try_sparse_prefill_gpu(
                                &q_sparse,
                                &iq_sparse,
                                &kc,
                                &main,
                                a + dense_n,
                                &cfg,
                            )?;
                        }
                        let y_sparse = match gpu_sparse {
                            Some(y) => y,
                            None => {
                                crate::models::zen7_telemetry::record_qsa_sparse_prefill_cpu_fallback(sparse_n);
                                let pos: Vec<usize> = (a + dense_n..a + n).collect();
                                let sel = select(&iq_sparse, &kc, &pos, &cfg)?;
                                sparse(&q_sparse, &sel, &main, kv_heads)?
                            }
                        };
                        Tensor::cat(&[&y_dense, &y_sparse], 1)?
                    }
                    None => {
                        let iq_seq = iq.get(b)?.narrow(0, 0, n)?;
                        let mut gpu_sparse: Option<Tensor> = None;
                        #[cfg(feature = "cuda")]
                        if gpu_sparse.is_none() && n > 1 {
                            gpu_sparse =
                                try_sparse_prefill_cuda(&q_seq, &iq_seq, &kc, &main, a, &cfg)?;
                        }
                        if gpu_sparse.is_none() && n > 1 {
                            gpu_sparse =
                                try_sparse_prefill_gpu(&q_seq, &iq_seq, &kc, &main, a, &cfg)?;
                        }
                        match gpu_sparse {
                            Some(y) => y,
                            None => {
                                if n > 1 {
                                    crate::models::zen7_telemetry::record_qsa_sparse_prefill_cpu_fallback(n);
                                } else {
                                    crate::models::zen7_telemetry::record_qsa_decode_eager_step();
                                }
                                let pos: Vec<usize> = (a..a + n).collect();
                                let sel = select(&iq_seq, &kc, &pos, &cfg)?;
                                sparse(&q_seq, &sel, &main, kv_heads)?
                            }
                        }
                    }
                }
            }
        };
        let y = Tensor::cat(
            &[
                &y,
                &Tensor::zeros((heads, seq - n, head_dim), y.dtype(), y.device())?,
            ],
            1,
        )?;
        ys.push(y.transpose(0, 1)?.reshape((seq, heads * head_dim))?);
    }
    attn.output_with_deltas(&Tensor::stack(&ys, 0)?, &gate, u.dtype(), layer_idx, deltas)
}

/// Unlimited QSA Sliding Window eager forward on `u` `[B, S, hidden]`: streams arbitrarily long
/// sequences through strictly O(1) bounded `(kv, index)` caches partitioned into
/// `(Sink [0..S), QSA Landmarks [S..S+L), Recent Window [S+L..cap))`, using exact cache-space
/// partial-RoPE inverse shifts upon eviction and bounded logical positions `< cap`.
#[allow(dead_code)]
pub(crate) fn forward_sliding(
    attn: &GatedFullAttention,
    indexer: &Indexer,
    u: &Tensor,
    kv: &mut KvCache,
    index: &mut KvCache,
    sliding: &mut crate::kv_cache::QsaSlidingLayerState,
) -> Result<Tensor> {
    forward_sliding_with_deltas(attn, indexer, u, kv, index, sliding, 0, &[], None)
}

/// [`forward_sliding`] with Zen 8 Kai-Gated Eviction-to-TTT-MLP Fast-Weight Absorption & Readout.
#[allow(dead_code)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_sliding_with_ttt(
    attn: &GatedFullAttention,
    indexer: &Indexer,
    u: &Tensor,
    kv: &mut KvCache,
    index: &mut KvCache,
    sliding: &mut crate::kv_cache::QsaSlidingLayerState,
    ttt_weights: &crate::kv_cache::Zen8TttLayerWeights,
    ttt_state: &mut crate::kv_cache::Zen8TttLayerState,
) -> Result<Tensor> {
    forward_sliding_with_deltas(
        attn,
        indexer,
        u,
        kv,
        index,
        sliding,
        0,
        &[],
        Some((ttt_weights, ttt_state)),
    )
}

/// Ensures an eager [`KvCache::Normal`] can hold up to `cap` tokens in O(1) bounded memory
/// without triggering `SingleCache::append` growth past `max_seq_len` (e.g., when `cap` is not a
/// multiple of `NormalCache::CACHE_GROW_SIZE`, such as Zen 7's default `5184`).
fn ensure_sliding_cache_capacity(cache: &mut KvCache, cap: usize) {
    if let KvCache::Normal { k, v } = cache {
        let grow = crate::kv_cache::NormalCache::CACHE_GROW_SIZE;
        let padded_max = cap.max(1).next_multiple_of(grow);
        for single in [k, v] {
            if single.all_data.is_none() {
                single.capacity_seq_len = cap.max(1);
                single.max_seq_len = single.max_seq_len.max(cap.max(1));
            } else {
                single.max_seq_len = single.max_seq_len.max(padded_max);
            }
        }
    }
}

/// [`forward_sliding`] with optional per-batch-row [`hanzo_quant::CompressedDeltaBundle`]
/// residuals on `self_attn.{q_proj, k_proj, v_proj, o_proj}` and optional Zen 8 Kai-Gated
/// Eviction-to-TTT-MLP fast-weight absorption + query-conditioned readout.
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_sliding_with_deltas(
    attn: &GatedFullAttention,
    indexer: &Indexer,
    u: &Tensor,
    kv: &mut KvCache,
    index: &mut KvCache,
    sliding: &mut crate::kv_cache::QsaSlidingLayerState,
    layer_idx: usize,
    deltas: &[crate::models::zen7_adapters::RowDeltaStack],
    mut zen8_ttt: Option<(
        &crate::kv_cache::Zen8TttLayerWeights,
        &mut crate::kv_cache::Zen8TttLayerState,
    )>,
) -> Result<Tensor> {
    let (b_sz, seq, hidden) = u.dims3()?;
    if seq == 0 {
        return Tensor::zeros((b_sz, 0, hidden), u.dtype(), u.device());
    }
    if attn.stateless() {
        hanzo_ml::bail!("QSA sliding window requires stateful inference caches");
    }
    let cfg = match crate::policy::active_qsa_top_k() {
        Some(k) => indexer.cfg.with_top_k_override(k),
        None => indexer.cfg,
    };
    if sliding.zones.ratio != cfg.ratio {
        hanzo_ml::bail!(
            "QSA sliding window ratio {} does not match indexer ratio {}",
            sliding.zones.ratio,
            cfg.ratio
        );
    }

    ensure_sliding_cache_capacity(kv, sliding.zones.capacity);
    ensure_sliding_cache_capacity(index, sliding.zones.capacity);

    let (heads, kv_heads, head_dim) = attn.heads();
    let mut consumed = 0usize;
    let mut chunk_outputs: Vec<Tensor> = Vec::new();

    while consumed < seq {
        let cur_len = kv.current_seq_len();
        let max_sub = sliding.max_sub_chunk(cur_len);
        let sub_n = (seq - consumed).min(max_sub);
        let u_sub = u.narrow(1, consumed, sub_n)?;

        // 1. Compact Zone 2 (promote landmarks + exact partial-RoPE R(-delta)) before appending.
        let evict_report = sliding.evict_if_needed_with_report(kv, index, sub_n, attn.rotary())?;
        if evict_report.delta > 0 {
            if let Some((ttt_w, ttt_st)) = zen8_ttt.as_mut() {
                ttt_st.on_zone2_eviction(ttt_w, &evict_report, sliding.zones.ratio)?;
            }
        }

        // 2. Compute strictly bounded logical RoPE positions [a .. a + sub_n) <= cap.
        let a = kv.current_seq_len();
        if let Some((_, ttt_st)) = zen8_ttt.as_mut() {
            ttt_st.append_zone2_hidden(&u_sub, a, sliding.zones.window_start())?;
        }
        let logical_pos =
            crate::kv_cache::bounded_logical_positions(a, sub_n, sliding.zones.capacity)?;
        let pos_vec: Vec<u32> = (0..b_sz).flat_map(|_| logical_pos.iter().copied()).collect();
        let pos_1d = Tensor::from_vec(pos_vec, (b_sz, sub_n), u.device())?;
        let planes = Tensor::stack(&[&pos_1d, &pos_1d, &pos_1d], 0)?;
        let sub_cos_sin = attn.rotary_cos_sin(&planes, u.dtype())?;

        // 3. Project main Q/K/V/gate and QSA indexer (iq, raw_k).
        let (q, k, v, gate) = attn.project_with_deltas(&u_sub, &sub_cos_sin, layer_idx, deltas)?;
        let need_sparse = a + sub_n > cfg.width();
        let need_iq = need_sparse || sliding.zones.landmarks > 0;
        let (iq_opt, raw) = if need_iq {
            let (iq, raw) = indexer.project(&u_sub, &sub_cos_sin)?;
            (Some(iq), raw)
        } else {
            (None, indexer.k.forward(&u_sub)?)
        };
        let raw = raw.to_dtype(k.dtype())?;

        // 4. Close QSA compressed groups and append to the bounded eager index cache.
        let mut closed_rows = Vec::with_capacity(b_sz);
        let p = a % cfg.ratio;
        for b in 0..b_sz {
            let prior = if p == 0 || p + sub_n < cfg.ratio {
                None
            } else {
                let idx_pair = Pair::eager(index, b)?;
                let tokens: Vec<u32> = (a - p..a).map(|t| t as u32).collect();
                Some(idx_pair.values(&idx_pair.at(&tokens)?)?.squeeze(0)?)
            };
            let raw_b = raw.get(b)?;
            closed_rows.push(indexer.closed(attn, &raw_b, prior.as_ref(), a, sub_n)?);
        }
        let closed = Tensor::stack(&closed_rows, 0)?;
        index.append(&closed.unsqueeze(1)?, &raw.unsqueeze(1)?)?;

        // Record original global start indices for any groups closed in this sub-chunk.
        let num_closed = (p + sub_n) / cfg.ratio;
        if num_closed > 0 {
            let first_logical_group = (a - p) / cfg.ratio;
            let first_global_start = sliding.global_tokens_seen.saturating_sub(p as u64);
            for j in 0..num_closed {
                sliding.record_closed_group(
                    first_logical_group + j,
                    first_global_start + (j * cfg.ratio) as u64,
                );
            }
        }

        // 5. Append main K/V to the bounded eager KV cache.
        let (k_all, v_all) = kv.append(&k, &v)?;

        // 6. Gather compressed keys `kc` once when needed for landmark scoring or sparse attention.
        let total_groups = (a + sub_n) / cfg.ratio;
        let mut kcs: Vec<Tensor> = Vec::new();
        if total_groups > 0 && (need_sparse || sliding.zones.landmarks > 0) {
            let end_tokens: Vec<u32> = (1..=total_groups)
                .map(|j| (j * cfg.ratio - 1) as u32)
                .collect();
            let at_ends = At::new(&end_tokens, None, u.device())?;
            kcs.reserve(b_sz);
            for b in 0..b_sz {
                let idx_pair = Pair::eager(index, b)?;
                kcs.push(idx_pair.keys(&at_ends)?.squeeze(0)?);
            }
        }

        // Update Zone 1 landmark priorities using QSA's own compressed-key indexer scores.
        if sliding.zones.landmarks > 0 && total_groups > 0 {
            let iq = iq_opt
                .as_ref()
                .ok_or_else(|| hanzo_ml::Error::msg("QSA sliding: missing indexer queries"))?;
            let mut batch_group_scores = vec![0.0f32; total_groups];
            for (b, kc_b) in kcs.iter().enumerate() {
                let s_t = scores(&iq.get(b)?, kc_b)?;
                let s_flat = s_t
                    .to_device(&Device::Cpu)?
                    .to_dtype(DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                let mut seq_max = vec![0.0f32; total_groups];
                for qi in 0..sub_n {
                    let vis = cfg.visible(a + qi).min(total_groups);
                    let row = &s_flat[qi * total_groups..qi * total_groups + vis];
                    for (g, &val) in row.iter().enumerate() {
                        if val > seq_max[g] {
                            seq_max[g] = val;
                        }
                    }
                }
                for (dst, src) in batch_group_scores.iter_mut().zip(seq_max.iter()) {
                    *dst += *src / b_sz as f32;
                }
            }
            sliding.update_group_scores(&batch_group_scores);
        }

        // 7. Attend over the bounded cache (dense when `a + sub_n <= cfg.width()`, sparse past it).
        let y_sub = if !need_sparse {
            #[cfg(feature = "metal")]
            let out = if q.device().is_metal() && sub_n == 1 {
                let scale = 1.0f32 / (head_dim as f32).sqrt();
                hanzo_nn::ops::sdpa(
                    &q.contiguous()?,
                    &k_all.contiguous()?,
                    &v_all.contiguous()?,
                    None,
                    false,
                    scale,
                    1.0,
                )?
                .transpose(1, 2)?
                .contiguous()?
                .reshape((b_sz, sub_n, heads * head_dim))?
            } else {
                attend(&q, &k_all, &v_all)?
                    .transpose(1, 2)?
                    .contiguous()?
                    .reshape((b_sz, sub_n, heads * head_dim))?
            };
            #[cfg(not(feature = "metal"))]
            let out = attend(&q, &k_all, &v_all)?
                .transpose(1, 2)?
                .contiguous()?
                .reshape((b_sz, sub_n, heads * head_dim))?;
            out
        } else {
            let iq = iq_opt
                .as_ref()
                .ok_or_else(|| hanzo_ml::Error::msg("QSA sliding: missing indexer queries"))?;
            let mut ys = Vec::with_capacity(b_sz);
            for b in 0..b_sz {
                let kc_b = if total_groups == 0 {
                    Tensor::zeros((0, cfg.dim), raw.dtype(), raw.device())?
                } else {
                    kcs[b].clone()
                };
                let main = Pair::eager(kv, b)?;
                let q_seq = q.get(b)?;
                let iq_seq = iq.get(b)?;
                let mut gpu_decoded = None;
                if sub_n == 1 && !q.device().is_cpu() {
                    let visible_g = cfg.visible(a).min(kc_b.dim(0)?);
                    if visible_g > cfg.blocks {
                        let tail_start = cfg.visible(a) * cfg.ratio;
                        let tail_len = (a + 1).saturating_sub(tail_start);
                        let out_width = cfg.blocks * cfg.ratio + tail_len;
                        let s_gpu = scores(&iq_seq, &kc_b.narrow(0, 0, visible_g)?)?;
                        let meta_t = Tensor::from_vec(
                            vec![visible_g as u32, tail_start as u32, tail_len as u32],
                            (3,),
                            q.device(),
                        )?;
                        if let Some(tokens_gpu) = hanzo_ml::dflash2_qsa::try_qsa_topk_expand(
                            &s_gpu, &meta_t, cfg.blocks, cfg.ratio, out_width,
                        )? {
                            let tokens_1d = tokens_gpu.squeeze(0)?;
                            if let (Some(k_sel), Some(v_sel)) = (
                                main.try_rows_by_tokens(&tokens_1d, true)?,
                                main.try_rows_by_tokens(&tokens_1d, false)?,
                            ) {
                                gpu_decoded = Some(attend_single_sparse(
                                    &q_seq, &k_sel, &v_sel, heads, kv_heads, head_dim,
                                )?);
                            }
                        }
                    }
                }
                let y_b = match gpu_decoded {
                    Some(y) => y,
                    None => {
                        let pos: Vec<usize> = (a..a + sub_n).collect();
                        let sel = select(&iq_seq, &kc_b, &pos, &cfg)?;
                        sparse(&q_seq, &sel, &main, kv_heads)?
                    }
                };
                ys.push(y_b.transpose(0, 1)?.reshape((sub_n, heads * head_dim))?);
            }
            Tensor::stack(&ys, 0)?
        };

        // 8. Output gate + projection, optional Zen 8 query-conditioned TTT-MLP residual readout,
        // and advance unbounded global position counter.
        let mut y_out = attn.output_with_deltas(&y_sub, &gate, u.dtype(), layer_idx, deltas)?;
        if let Some((ttt_w, ttt_st)) = zen8_ttt.as_ref() {
            let (delta_ttt, _mean_gate) = ttt_st.readout(ttt_w, &u_sub)?;
            y_out = y_out.add(&delta_ttt)?;
        }
        chunk_outputs.push(y_out);
        sliding.global_tokens_seen = sliding.global_tokens_seen.saturating_add(sub_n as u64);
        consumed += sub_n;
    }

    if chunk_outputs.len() == 1 {
        Ok(chunk_outputs.pop().unwrap())
    } else {
        Tensor::cat(&chunk_outputs, 1)
    }
}

#[cfg(test)]
mod reference {
    //! Plain f64 transcriptions of each rule.

    /// Gemma RMS norm with its `1 + w` already in `w`.
    pub(super) fn norm(x: &[f64], w: &[f64], eps: f64) -> Vec<f64> {
        let r = 1.0 / (x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64 + eps).sqrt();
        x.iter().zip(w).map(|(v, w)| v * r * w).collect()
    }

    /// NeoX rotate-half over the leading `rot` dims at `pos`, frequency `i` being
    /// `theta^(-2i/rot)`.
    pub(super) fn rope(x: &mut [f64], pos: usize, rot: usize, theta: f64) {
        let half = rot / 2;
        for i in 0..half {
            let a = pos as f64 * theta.powf(-2.0 * i as f64 / rot as f64);
            let (x0, x1) = (x[i], x[i + half]);
            x[i] = x0 * a.cos() - x1 * a.sin();
            x[i + half] = x1 * a.cos() + x0 * a.sin();
        }
    }

    pub(super) fn linear(x: &[f64], w: &[f64]) -> Vec<f64> {
        w.chunks(x.len())
            .map(|r| r.iter().zip(x).map(|(a, b)| a * b).sum())
            .collect()
    }

    /// Normed, roped queries `[heads·dim]` and the raw key of one token.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn project(
        u: &[f64],
        wq: &[f64],
        wk: &[f64],
        qn: &[f64],
        eps: f64,
        pos: usize,
        rot: usize,
        theta: f64,
    ) -> (Vec<f64>, Vec<f64>) {
        let q = linear(u, wq)
            .chunks(qn.len())
            .flat_map(|h| {
                let mut h = norm(h, qn, eps);
                rope(&mut h, pos, rot, theta);
                h
            })
            .collect();
        (q, linear(u, wk))
    }

    /// The group mean, rounded to bf16.
    pub(super) fn pool(raw: &[Vec<f64>]) -> Vec<f64> {
        (0..raw[0].len())
            .map(|d| {
                let mean = raw.iter().map(|k| k[d]).sum::<f64>() / raw.len() as f64;
                half::bf16::from_f64(mean).to_f64()
            })
            .collect()
    }

    /// Group scores of a query `[heads·dim]` at `p` over its visible compressed keys.
    pub(super) fn scores(q: &[f64], kc: &[Vec<f64>], p: usize, ratio: usize) -> Vec<f64> {
        let dim = kc.first().map_or(1, Vec::len);
        kc.iter()
            .take((p + 1) / ratio)
            .map(|k| {
                q.chunks(dim)
                    .map(|h| h.iter().zip(k).map(|(a, b)| a * b).sum::<f64>().max(0.0))
                    .sum::<f64>()
                    / (dim as f64).sqrt()
            })
            .collect()
    }

    /// Brute-force selection of a query at `p`: a visible group is kept when fewer than `blocks`
    /// groups outrank it, outranking meaning a higher score or an equal one at a lower index;
    /// kept groups expand to their tokens, then the tail.
    pub(super) fn select(
        q: &[f64],
        kc: &[Vec<f64>],
        p: usize,
        ratio: usize,
        blocks: usize,
    ) -> Vec<u32> {
        let s = scores(q, kc, p, ratio);
        let mut row = Vec::new();
        for j in 0..s.len() {
            let above = (0..s.len())
                .filter(|&i| s[i] > s[j] || (s[i] == s[j] && i < j))
                .count();
            if above < blocks {
                row.extend((j * ratio..(j + 1) * ratio).map(|t| t as u32));
            }
        }
        row.extend(((p + 1) / ratio * ratio..=p).map(|t| t as u32));
        row
    }

    /// Sparse GQA of one query `[heads·dim]` over the rows `tokens` of `k` and `v`
    /// `[token, kv_heads, dim]`: softmax of `scale·q·k` over them.
    pub(super) fn attend(
        q: &[f64],
        k: &[f64],
        v: &[f64],
        tokens: &[u32],
        kv_heads: usize,
        dim: usize,
        scale: f64,
    ) -> Vec<f64> {
        let heads = q.len() / dim;
        let mut out = vec![0.0; heads * dim];
        for (h, (qh, oh)) in q.chunks(dim).zip(out.chunks_mut(dim)).enumerate() {
            let at = |t: u32| (t as usize * kv_heads + h / (heads / kv_heads)) * dim;
            let logit: Vec<f64> = tokens
                .iter()
                .map(|&t| scale * qh.iter().zip(&k[at(t)..]).map(|(a, b)| a * b).sum::<f64>())
                .collect();
            let max = logit.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let w: Vec<f64> = logit.iter().map(|l| (l - max).exp()).collect();
            let z: f64 = w.iter().sum();
            for (&t, w) in tokens.iter().zip(&w) {
                for (o, x) in oh.iter_mut().zip(&v[at(t)..at(t) + dim]) {
                    *o += w / z * x;
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layers::Qwen3VLRotaryEmbedding;
    use hanzo_ml::quantized::{gguf_file, GgmlDType, QTensor};
    use rand::{rngs::StdRng, Rng, SeedableRng};
    use std::collections::HashMap;

    const HIDDEN: usize = 24;
    const ROT: usize = 8;
    const THETA: f32 = 1e7;
    const EPS: f32 = 1e-6;

    /// Multiples of `1/steps` in [-1, 1]. With a small `steps` they are bf16-exact and every dot
    /// product of them is exact in f32, so the f64 references rank the very same values.
    fn grid(rng: &mut StdRng, n: usize, steps: i32) -> Vec<f32> {
        (0..n)
            .map(|_| rng.random_range(-steps..=steps) as f32 / steps as f32)
            .collect()
    }

    fn wide(x: &[f32]) -> Vec<f64> {
        x.iter().map(|&v| f64::from(v)).collect()
    }

    fn f64s(t: &Tensor) -> Result<Vec<f64>> {
        t.to_dtype(DType::F64)?.flatten_all()?.to_vec1::<f64>()
    }

    /// Max error within `tol` of the reference's largest magnitude (at least 1).
    fn within(got: &Tensor, want: &[f64], tol: f64, what: &str) -> Result<()> {
        let got = f64s(got)?;
        assert_eq!(got.len(), want.len(), "{what}: length");
        let scale = want.iter().fold(1f64, |m, v| m.max(v.abs()));
        let err = got
            .iter()
            .zip(want)
            .fold(0f64, |m, (a, b)| m.max((a - b).abs()));
        assert!(err <= tol * scale, "{what}: error {err} at scale {scale}");
        Ok(())
    }

    fn close(got: &Tensor, want: &[f64], what: &str) -> Result<()> {
        within(got, want, 1e-5, what)
    }

    /// Each bf16 value is the reference rounded once: within half a bf16 ulp of it, which is
    /// `2^(⌊log2 |v|⌋ - 8)` as bf16 keeps 8 significant bits, plus the f32 arithmetic's own error.
    /// A second rounding costs up to another half ulp.
    fn rounded_once(got: &Tensor, want: &[f64], what: &str) -> Result<()> {
        assert_eq!(got.dtype(), DType::BF16, "{what}: dtype");
        let got = f64s(got)?;
        assert_eq!(got.len(), want.len(), "{what}: length");
        let scale = want.iter().fold(0f64, |m, v| m.max(v.abs()));
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            let half = f64::from_bits(w.abs().to_bits() & 0x7ff0_0000_0000_0000) / 256.0;
            assert!(
                (g - w).abs() <= half + 1e-6 * scale,
                "{what}[{i}] = {g}, reference {w}: more than one rounding"
            );
        }
        Ok(())
    }

    /// `[3, 1, S]` MRoPE position ids with the three planes equal, as for text.
    fn planes(pos: &[usize], dev: &Device) -> Result<Tensor> {
        let p: Vec<u32> = pos.iter().map(|&p| p as u32).collect();
        Tensor::from_vec(p.repeat(3), (3, 1, pos.len()), dev)
    }

    /// Gemma norm weights as the GGUF stores them, f32 `1 + w`: `w` is a bf16 checkpoint value
    /// near -0.17, so most `1 + w` need more bits than bf16 keeps.
    fn folded(rng: &mut StdRng, n: usize) -> Vec<f32> {
        (0..n)
            .map(|_| 1.0 + half::bf16::from_f32(rng.random_range(-0.3..-0.05)).to_f32())
            .collect()
    }

    struct Weights {
        q: Vec<f32>,
        k: Vec<f32>,
        q_norm: Vec<f32>,
        k_norm: Vec<f32>,
    }

    /// A GGUF holding one QSA layer's indexer keys and `blk.3.indexer.*` tensors, projections in
    /// BF16 as the real file stores them.
    fn fixture(path: &std::path::Path, cfg: &Config, rng: &mut StdRng) -> Result<Weights> {
        let w = Weights {
            q: grid(rng, cfg.heads * cfg.dim * HIDDEN, 16),
            k: grid(rng, cfg.dim * HIDDEN, 16),
            q_norm: folded(rng, cfg.dim),
            k_norm: folded(rng, cfg.dim),
        };
        let dev = Device::Cpu;
        let q = QTensor::quantize(
            &Tensor::from_vec(w.q.clone(), (cfg.heads * cfg.dim, HIDDEN), &dev)?,
            GgmlDType::BF16,
        )?;
        let k = QTensor::quantize(
            &Tensor::from_vec(w.k.clone(), (cfg.dim, HIDDEN), &dev)?,
            GgmlDType::BF16,
        )?;
        let qn = QTensor::quantize(
            &Tensor::from_vec(w.q_norm.clone(), cfg.dim, &dev)?,
            GgmlDType::F32,
        )?;
        let kn = QTensor::quantize(
            &Tensor::from_vec(w.k_norm.clone(), cfg.dim, &dev)?,
            GgmlDType::F32,
        )?;
        let tensors = [
            ("blk.3.indexer.q_proj.weight", &q),
            ("blk.3.indexer.k_proj.weight", &k),
            ("blk.3.indexer.q_norm.weight", &qn),
            ("blk.3.indexer.k_norm.weight", &kn),
        ];
        let u32v = |v: usize| gguf_file::Value::U32(v as u32);
        let ratios = gguf_file::Value::Array(
            [0, 0, 0, cfg.ratio as i32]
                .map(gguf_file::Value::I32)
                .to_vec(),
        );
        let arch = gguf_file::Value::String("zen6".to_string());
        let (heads, dim, top_k) = (u32v(cfg.heads), u32v(cfg.dim), u32v(cfg.blocks * cfg.ratio));
        let metadata = [
            ("general.architecture", &arch),
            ("zen6.attention.indexer.head_count", &heads),
            ("zen6.attention.indexer.key_length", &dim),
            ("zen6.attention.indexer.top_k", &top_k),
            ("zen6.attention.compress_ratios", &ratios),
        ];
        let mut file = std::fs::File::create(path).map_err(hanzo_ml::Error::msg)?;
        gguf_file::write(&mut file, &metadata, &tensors)?;
        Ok(w)
    }

    /// Layer 3's config and indexer, read back from the GGUF at `path`.
    fn load(path: &std::path::Path) -> Result<(Config, Indexer)> {
        let mut files = [std::fs::File::open(path).map_err(hanzo_ml::Error::msg)?];
        let mut readers: Vec<&mut std::fs::File> = files.iter_mut().collect();
        let mut ct = Content::from_readers(&mut readers)?;
        let cfg = Config::from_gguf(
            &ContentMetadata {
                path_prefix: "zen6",
                metadata: ct.get_metadata(),
            },
            3,
        )?
        .expect("layer 3 has an indexer");
        let indexer = Indexer::from_gguf(&mut ct, "blk.3", cfg, EPS, &Device::Cpu)?;
        Ok((cfg, indexer))
    }

    /// The production header's values give 512 groups and a width of 2051; a GDN layer, whose
    /// ratio is 0, and the MTP layer, past the table, have no indexer.
    #[test]
    fn config_reads_gguf_keys() -> Result<()> {
        use gguf_file::Value;
        let ratios = (0..48)
            .map(|l| Value::I32(if l % 4 == 3 { 4 } else { 0 }))
            .collect();
        let metadata: HashMap<String, Value> = [
            ("indexer.head_count", Value::U32(4)),
            ("indexer.key_length", Value::U32(128)),
            ("indexer.top_k", Value::U32(2048)),
            ("compress_ratios", Value::Array(ratios)),
        ]
        .into_iter()
        .map(|(k, v)| (format!("zen6.attention.{k}"), v))
        .collect();
        let md = ContentMetadata {
            path_prefix: "zen6",
            metadata: &metadata,
        };
        let cfg = Config::from_gguf(&md, 47)?;
        assert_eq!(
            cfg,
            Some(Config {
                heads: 4,
                dim: 128,
                ratio: 4,
                blocks: 512
            })
        );
        assert_eq!(cfg.map(|c| c.width()), Some(2051));
        assert_eq!(Config::from_gguf(&md, 46)?, None);
        assert_eq!(Config::from_gguf(&md, 48)?, None);
        Ok(())
    }

    /// `project` and `compress`, loaded from a GGUF, match the f64 references. The raw keys sit
    /// on a 1/4096 grid, so the f32 mean is exact and only the bf16 rounding separates it from the
    /// f64 mean; skipping that rounding misses the reference by far more than the tolerance.
    #[test]
    fn indexer_matches_reference() -> Result<()> {
        let dev = Device::Cpu;
        let mut rng = StdRng::seed_from_u64(0x7173_6101);
        let dir = tempfile::tempdir().map_err(hanzo_ml::Error::msg)?;
        let path = dir.path().join("qsa.gguf");
        let tiny = Config {
            heads: 2,
            dim: 16,
            ratio: 4,
            blocks: 2,
        };
        let w = fixture(&path, &tiny, &mut rng)?;
        let (cfg, indexer) = load(&path)?;
        assert_eq!((cfg, cfg.width()), (tiny, 11));
        let rotary = Qwen3VLRotaryEmbedding::new(THETA, ROT, &dev, vec![2, 1, 1])?;

        // A chunk at positions 5..16.
        let pos: Vec<usize> = (5..16).collect();
        let u = grid(&mut rng, pos.len() * HIDDEN, 16);
        let (q, k) = indexer.project(
            &Tensor::from_vec(u.clone(), (1, pos.len(), HIDDEN), &dev)?,
            &rotary.compute_cos_sin(&planes(&pos, &dev)?, DType::F32)?,
        )?;
        let (mut want_q, mut want_k) = (Vec::new(), Vec::new());
        for (x, &p) in u.chunks(HIDDEN).zip(&pos) {
            let (q, k) = reference::project(
                &wide(x),
                &wide(&w.q),
                &wide(&w.k),
                &wide(&w.q_norm),
                f64::from(EPS),
                p,
                ROT,
                f64::from(THETA),
            );
            want_q.extend(q);
            want_k.extend(k);
        }
        assert_eq!(q.dims(), &[1, pos.len(), cfg.heads, cfg.dim]);
        close(&q, &want_q, "queries")?;
        close(&k, &want_k, "raw keys")?;

        // Groups 3, 4 and 5, roped at their first positions 12, 16 and 20.
        let groups = [3usize, 4, 5];
        let raw = grid(&mut rng, groups.len() * cfg.ratio * cfg.dim, 4096);
        let first: Vec<usize> = groups.iter().map(|j| j * cfg.ratio).collect();
        let kc = indexer.compress(
            &Tensor::from_vec(raw.clone(), (groups.len() * cfg.ratio, cfg.dim), &dev)?,
            &rotary.compute_cos_sin(&planes(&first, &dev)?, DType::F32)?,
        )?;
        let (mut want, mut plain) = (Vec::new(), Vec::new());
        for (keys, &p) in raw.chunks(cfg.ratio * cfg.dim).zip(&first) {
            let keys: Vec<Vec<f64>> = keys.chunks(cfg.dim).map(wide).collect();
            let mean: Vec<f64> = (0..cfg.dim)
                .map(|d| keys.iter().map(|k| k[d]).sum::<f64>() / cfg.ratio as f64)
                .collect();
            for (pooled, out) in [(reference::pool(&keys), &mut want), (mean, &mut plain)] {
                let mut y = reference::norm(&pooled, &wide(&w.k_norm), f64::from(EPS));
                reference::rope(&mut y, p, ROT, f64::from(THETA));
                out.extend(y);
            }
        }
        assert_eq!(kc.dims(), &[groups.len(), cfg.dim]);
        close(&kc, &want, "compressed keys")?;
        let got = kc.flatten_all()?.to_vec1::<f32>()?;
        let miss = got
            .iter()
            .zip(&plain)
            .fold(0f64, |m, (a, b)| m.max((f64::from(*a) - b).abs()));
        assert!(miss > 1e-4, "the bf16 rounding left no trace ({miss})");
        Ok(())
    }

    /// With bf16 activations each norm keeps x, its rms and the f32 weight `1 + w` in f32 and
    /// rounds once, before RoPE (the query and the compressed key alike). RoPE at position 0 is
    /// the identity, so each output is that one rounding of the f64 norm of the bf16 values the
    /// indexer normed. Rounding `1 + w` to bf16 first moves many outputs an ulp. The bound is half
    /// a bf16 ulp, not 1e-5, because the bf16 rounding is what is under test.
    #[test]
    fn norms_round_once() -> Result<()> {
        let dev = Device::Cpu;
        let mut rng = StdRng::seed_from_u64(0x7173_6105);
        let dir = tempfile::tempdir().map_err(hanzo_ml::Error::msg)?;
        let path = dir.path().join("qsa.gguf");
        let tiny = Config {
            heads: 2,
            dim: 16,
            ratio: 4,
            blocks: 2,
        };
        let w = fixture(&path, &tiny, &mut rng)?;
        let (cfg, indexer) = load(&path)?;
        let rotary = Qwen3VLRotaryEmbedding::new(THETA, ROT, &dev, vec![2, 1, 1])?;
        let origin = |n: usize| rotary.compute_cos_sin(&planes(&vec![0; n], &dev)?, DType::BF16);

        let s = 11;
        let u = Tensor::from_vec(grid(&mut rng, s * HIDDEN, 16), (1, s, HIDDEN), &dev)?
            .to_dtype(DType::BF16)?;
        let (q, _) = indexer.project(&u, &origin(s)?)?;
        let want: Vec<f64> = f64s(&indexer.q.forward(&u)?)?
            .chunks(cfg.dim)
            .flat_map(|h| reference::norm(h, &wide(&w.q_norm), f64::from(EPS)))
            .collect();
        rounded_once(&q, &want, "queries")?;

        let groups = 3;
        let raw = Tensor::from_vec(
            grid(&mut rng, groups * cfg.ratio * cfg.dim, 4096),
            (groups * cfg.ratio, cfg.dim),
            &dev,
        )?
        .to_dtype(DType::BF16)?;
        let kc = indexer.compress(&raw, &origin(groups)?)?;
        let want: Vec<f64> = f64s(&raw)?
            .chunks(cfg.ratio * cfg.dim)
            .flat_map(|keys| {
                let keys: Vec<Vec<f64>> = keys.chunks(cfg.dim).map(<[f64]>::to_vec).collect();
                reference::norm(&reference::pool(&keys), &wide(&w.k_norm), f64::from(EPS))
            })
            .collect();
        rounded_once(&kc, &want, "compressed keys")
    }

    /// Value descending, ties to the lower index, -0 tying +0, emitted ascending. Ordering -0
    /// below +0, as a bare `total_cmp` does, would pick index 2 over index 1 at `k = 4`.
    #[test]
    fn top_follows_det_rule() {
        let s = [0.5, -0.0, 0.0, 0.5, -0.0, 1.0, 0.0];
        assert_eq!(top(&s, 2), vec![0, 5]);
        assert_eq!(top(&s, 4), vec![0, 1, 3, 5]);
        assert_eq!(top(&s, 5), vec![0, 1, 2, 3, 5]);
        assert_eq!(top(&s, 7), (0..7).collect::<Vec<_>>());
        assert_eq!(top(&s, 9), (0..7).collect::<Vec<_>>());
    }

    /// Every query of a 61-token sequence against the brute-force reference. Zero keys score
    /// exactly 0 against every query and copied keys tie exactly with their source, so many rows
    /// cut the ranking inside a run of equal scores, zeros and non-zeros both. The queries arrive
    /// in two scrambled orders so the scored rows are not contiguous.
    #[test]
    fn select_matches_brute_force() -> Result<()> {
        let dev = Device::Cpu;
        let cfg = Config {
            heads: 2,
            dim: 16,
            ratio: 4,
            blocks: 3,
        };
        let (len, groups, d) = (61, 15, cfg.dim);
        let mut rng = StdRng::seed_from_u64(0x7173_6102);
        let q = grid(&mut rng, len * cfg.heads * d, 4);
        let mut kc = grid(&mut rng, groups * d, 4);
        for j in [1, 4, 6, 10, 13] {
            kc[j * d..(j + 1) * d].fill(0.0);
        }
        for (to, from) in [(9, 2), (12, 5), (14, 7)] {
            kc.copy_within(from * d..(from + 1) * d, to * d);
        }
        let keys: Vec<Vec<f64>> = kc.chunks(d).map(wide).collect();
        let kc = Tensor::from_vec(kc, (groups, d), &dev)?;
        for order in [
            (0..len).collect::<Vec<usize>>(),
            (0..len).map(|i| (i * 17) % len).collect(),
        ] {
            let rows: Vec<f32> = order
                .iter()
                .flat_map(|&p| q[p * cfg.heads * d..(p + 1) * cfg.heads * d].to_vec())
                .collect();
            let sel = select(
                &Tensor::from_vec(rows, (len, cfg.heads, d), &dev)?,
                &kc,
                &order,
                &cfg,
            )?;
            let (mut ties, mut zeros) = (0, 0);
            for (row, &p) in sel.iter().zip(&order) {
                let x = wide(&q[p * cfg.heads * d..(p + 1) * cfg.heads * d]);
                assert_eq!(
                    *row,
                    reference::select(&x, &keys, p, cfg.ratio, cfg.blocks),
                    "query at {p}"
                );
                let mut s = reference::scores(&x, &keys, p, cfg.ratio);
                s.sort_by(|a, b| b.total_cmp(a));
                if s.len() > cfg.blocks && s[cfg.blocks - 1] == s[cfg.blocks] {
                    ties += 1;
                    zeros += usize::from(s[cfg.blocks] == 0.0);
                }
            }
            assert!(
                zeros > 0 && ties > zeros,
                "cuts inside ties: {ties}, at zero: {zeros}"
            );
        }
        Ok(())
    }

    /// Up to `width` tokens every query attends every position up to its own; one token more and
    /// the last query drops a group.
    #[test]
    fn select_is_dense_within_budget() -> Result<()> {
        let dev = Device::Cpu;
        let cfg = Config {
            heads: 2,
            dim: 16,
            ratio: 4,
            blocks: 3,
        };
        let width = cfg.width();
        let mut rng = StdRng::seed_from_u64(0x7173_6103);
        for len in 1..=width + 1 {
            let groups = len / cfg.ratio;
            let pos: Vec<usize> = (0..len).collect();
            let sel = select(
                &Tensor::from_vec(
                    grid(&mut rng, len * cfg.heads * cfg.dim, 64),
                    (len, cfg.heads, cfg.dim),
                    &dev,
                )?,
                &Tensor::from_vec(
                    grid(&mut rng, groups * cfg.dim, 64),
                    (groups, cfg.dim),
                    &dev,
                )?,
                &pos,
                &cfg,
            )?;
            for (p, row) in sel.iter().enumerate() {
                if p < width {
                    assert_eq!(*row, (0..=p as u32).collect::<Vec<_>>(), "len {len}, p {p}");
                } else {
                    assert_eq!(row.len(), cfg.blocks * cfg.ratio, "len {len}, query at {p}");
                }
            }
        }
        Ok(())
    }

    /// Paged caches holding rows `[token, heads, dim]` of tokens placed through `table`, NaN in
    /// every other slot: the standard `[blocks, heads, dim / x, size, x]` and
    /// `[blocks, heads, dim, size]` by the index arithmetic of the engine's `reshape_and_cache`
    /// kernels, and FlashInfer's `[blocks, heads, size, dim]` of each.
    #[allow(clippy::type_complexity)]
    fn paged(
        k: &[f32],
        v: &[f32],
        table: &[u32],
        (blocks, heads, dim, size, x): (usize, usize, usize, usize, usize),
    ) -> Result<((Tensor, Tensor), (Tensor, Tensor))> {
        let n = blocks * heads * dim * size;
        let (mut kc, mut vc) = (vec![f32::NAN; n], vec![f32::NAN; n]);
        let (mut kh, mut vh) = (vec![f32::NAN; n], vec![f32::NAN; n]);
        for t in 0..k.len() / (heads * dim) {
            let (b, o) = (table[t / size] as usize, t % size);
            for h in 0..heads {
                for d in 0..dim {
                    let src = (t * heads + h) * dim + d;
                    kc[(((b * heads + h) * (dim / x) + d / x) * size + o) * x + d % x] = k[src];
                    vc[((b * heads + h) * dim + d) * size + o] = v[src];
                    kh[((b * heads + h) * size + o) * dim + d] = k[src];
                    vh[((b * heads + h) * size + o) * dim + d] = v[src];
                }
            }
        }
        let dev = Device::Cpu;
        Ok((
            (
                Tensor::from_vec(kc, (blocks, heads, dim / x, size, x), &dev)?,
                Tensor::from_vec(vc, (blocks, heads, dim, size), &dev)?,
            ),
            (
                Tensor::from_vec(kh, (blocks, heads, size, dim), &dev)?,
                Tensor::from_vec(vh, (blocks, heads, size, dim), &dev)?,
            ),
        ))
    }

    /// Rows read through a block table from both paged layouts, and from an eager cache, are the
    /// rows written; unwritten slots, which hold NaN, are never read.
    #[test]
    fn rows_read_back_through_every_layout() -> Result<()> {
        let dev = Device::Cpu;
        let (heads, dim, size, x, len) = (2usize, 8usize, 4usize, 4usize, 13usize);
        let table = [5u32, 1, 3, 0];
        let mut rng = StdRng::seed_from_u64(0x7173_6106);
        let k = grid(&mut rng, len * heads * dim, 64);
        let v = grid(&mut rng, len * heads * dim, 64);
        let tokens = [12u32, 0, 7, 3, 4, 11];
        let want = |x: &[f32]| -> Vec<f64> {
            (0..heads)
                .flat_map(|h| {
                    tokens.iter().flat_map(move |&t| {
                        x[(t as usize * heads + h) * dim..(t as usize * heads + h + 1) * dim]
                            .to_vec()
                    })
                })
                .map(f64::from)
                .collect()
        };

        let (standard, hnd) = paged(&k, &v, &table, (6, heads, dim, size, x))?;
        let pair = Pair::paged(&standard, &table, size)?;
        let at = pair.at(&tokens)?;
        close(&pair.keys(&at)?, &want(&k), "standard keys")?;
        close(&pair.values(&at)?, &want(&v), "standard values")?;

        let pair = Pair::Paged {
            k: &hnd.0,
            v: &hnd.1,
            k_scale: None,
            v_scale: None,
            target_dtype: None,
            layout: (Layout::Hnd, Layout::Hnd),
            table: &table,
            table_gpu: None,
            size,
        };
        let at = pair.at(&tokens)?;
        close(&pair.keys(&at)?, &want(&k), "flashinfer keys")?;
        close(&pair.values(&at)?, &want(&v), "flashinfer values")?;

        // An eager cache `[1, heads, capacity, dim]` with room past the sequence.
        let eager = |x: &[f32]| -> Result<Tensor> {
            Tensor::from_vec(x.to_vec(), (1, len, heads, dim), &dev)?
                .transpose(1, 2)?
                .pad_with_zeros(2, 0, 3)?
                .contiguous()
        };
        let pair = Pair::Eager(eager(&k)?, eager(&v)?);
        let at = pair.at(&tokens)?;
        close(&pair.keys(&at)?, &want(&k), "eager keys")?;
        close(&pair.values(&at)?, &want(&v), "eager values")
    }

    /// [`attend`] over selections read from a paged cache equals the f64 reference restricted to
    /// each query's tokens, whether the queries group or not, and differs from plain causal
    /// attention. Selections of neighbouring queries overlap by construction, so some groups hold
    /// several queries.
    #[test]
    fn attend_equals_reference_over_selections() -> Result<()> {
        let dev = Device::Cpu;
        let (heads, kv_heads, hd, len, size) = (4usize, 2usize, 8usize, 40usize, 8usize);
        let table = [6u32, 2, 9, 0, 4];
        let mut rng = StdRng::seed_from_u64(0x7173_6104);
        let mut uniform =
            |n: usize| -> Vec<f32> { (0..n).map(|_| rng.random_range(-1.0f32..1.0)).collect() };
        let pos: Vec<usize> = (24..40).collect();
        let (q, k, v) = (
            uniform(pos.len() * heads * hd),
            uniform(len * kv_heads * hd),
            uniform(len * kv_heads * hd),
        );
        // Each query keeps groups 0 and 2 and one that walks with it, all behind it, then its
        // tail.
        let sel: Vec<Vec<u32>> = pos
            .iter()
            .map(|&p| {
                [0, 2, p / 4 - 3]
                    .into_iter()
                    .flat_map(|j| j * 4..j * 4 + 4)
                    .chain((p + 1) / 4 * 4..=p)
                    .map(|t| t as u32)
                    .collect()
            })
            .collect();
        let (cache, _) = paged(&k, &v, &table, (10, kv_heads, hd, size, 4))?;
        let pair = Pair::paged(&cache, &table, size)?;
        let scale = 1.0 / (hd as f64).sqrt();
        // `[heads, n, hd]` from rows `[n, heads, hd]`.
        let qt = Tensor::from_vec(q.clone(), (pos.len(), heads, hd), &dev)?
            .transpose(0, 1)?
            .contiguous()?;
        let got = sparse(&qt, &sel, &pair, kv_heads)?;
        let want: Vec<f64> = q
            .chunks(heads * hd)
            .zip(&sel)
            .flat_map(|(x, s)| {
                reference::attend(&wide(x), &wide(&k), &wide(&v), s, kv_heads, hd, scale)
            })
            .collect();
        within(&got.transpose(0, 1)?, &want, 1e-5, "sparse attention")?;

        let causal: Vec<Vec<u32>> = pos.iter().map(|&p| (0..=p as u32).collect()).collect();
        let dense = sparse(&qt, &causal, &pair, kv_heads)?;
        let gap = (dense - &got)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(gap > 1e-2, "the selection changed nothing ({gap})");
        Ok(())
    }

    /// The layer shape: 4 query heads over 2 K/V heads of 16, 8 of them rotary, and an indexer of
    /// 2 heads of 16 keeping 2 groups of 4, a width of 11 tokens.
    const LAYER: (usize, usize, usize) = (4, 2, 16);
    const LAYER_QSA: Config = Config {
        heads: 2,
        dim: 16,
        ratio: 4,
        blocks: 2,
    };

    /// One attention block `blk.3` with its indexer, eager, and the rotary it shares with it.
    fn layer(
        dir: &std::path::Path,
    ) -> Result<(GatedFullAttention, Indexer, Qwen3VLRotaryEmbedding)> {
        use crate::models::quantized_qwen3_5_moe::PropsGGUF;
        let (heads, kv_heads, hd) = LAYER;
        let path = dir.join("layer.gguf");
        let mut rng = StdRng::seed_from_u64(0x7173_6107);
        fixture(&path, &LAYER_QSA, &mut rng)?;
        let mut tensors = Vec::new();
        for (name, shape) in [
            ("attn_q", vec![2 * heads * hd, HIDDEN]),
            ("attn_k", vec![kv_heads * hd, HIDDEN]),
            ("attn_v", vec![kv_heads * hd, HIDDEN]),
            ("attn_output", vec![HIDDEN, heads * hd]),
            ("attn_q_norm", vec![hd]),
            ("attn_k_norm", vec![hd]),
        ] {
            let n: usize = shape.iter().product();
            let shift = if shape.len() == 1 { 1.0 } else { 0.0 };
            let data: Vec<f32> = (0..n)
                .map(|_| shift + rng.random_range(-0.4f32..0.4))
                .collect();
            let t = QTensor::quantize(
                &Tensor::from_vec(data, shape, &Device::Cpu)?,
                GgmlDType::F32,
            )?;
            tensors.push((format!("blk.3.{name}.weight"), t));
        }
        // The indexer's file, with the attention tensors added.
        let mut files = [std::fs::File::open(&path).map_err(hanzo_ml::Error::msg)?];
        let mut readers: Vec<&mut std::fs::File> = files.iter_mut().collect();
        let mut ct = Content::from_readers(&mut readers)?;
        for name in ["q_proj", "k_proj", "q_norm", "k_norm"] {
            let name = format!("blk.3.indexer.{name}.weight");
            let t = ct.tensor(&name, &Device::Cpu)?;
            tensors.push((name, t));
        }
        let metadata: Vec<(String, gguf_file::Value)> = ct
            .get_metadata()
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        let full = dir.join("full.gguf");
        let mut file = std::fs::File::create(&full).map_err(hanzo_ml::Error::msg)?;
        gguf_file::write(
            &mut file,
            &metadata
                .iter()
                .map(|(k, v)| (k.as_str(), v))
                .collect::<Vec<_>>(),
            &tensors
                .iter()
                .map(|(n, t)| (n.as_str(), t))
                .collect::<Vec<_>>(),
        )?;
        let mut files = [std::fs::File::open(&full).map_err(hanzo_ml::Error::msg)?];
        let mut readers: Vec<&mut std::fs::File> = files.iter_mut().collect();
        let mut ct = Content::from_readers(&mut readers)?;
        let props = PropsGGUF {
            head_count: heads,
            head_count_kv: kv_heads,
            block_count: 4,
            embedding_length: HIDDEN,
            rms_norm_eps: EPS,
            max_seq_len: 64,
            rope_freq_base: THETA,
            head_dim: hd,
            rot_dim: ROT,
            mrope_section: vec![2, 1, 1],
            full_attention_interval: 4,
            conv_kernel: 4,
            head_k_dim: 4,
            head_v_dim: 4,
            num_k_heads: 1,
            num_v_heads: 1,
            num_experts: None,
            num_experts_per_tok: 0,
            moe_intermediate_size: 0,
            is_moe: false,
            nextn_predict_layers: 0,
        };
        let dev = Device::Cpu;
        let rotary = Qwen3VLRotaryEmbedding::new(THETA, ROT, &dev, vec![2, 1, 1])?;
        let attn = GatedFullAttention::load(
            &mut ct,
            "blk.3",
            &props,
            Arc::new(rotary.clone()),
            None,
            &dev,
            DType::F32,
        )?
        .qsa();
        let indexer = Indexer::from_gguf(&mut ct, "blk.3", LAYER_QSA, EPS, &dev)?;
        Ok((attn, indexer, rotary))
    }

    /// `u` through the layer in chunks of `chunks` tokens on fresh eager caches, the way the
    /// model feeds it: its causal mask for a prompt chunk, none for a single token.
    fn run(
        (attn, indexer, rotary): &(GatedFullAttention, Indexer, Qwen3VLRotaryEmbedding),
        u: &Tensor,
        chunks: &[usize],
        qsa: bool,
    ) -> Result<Tensor> {
        let dev = Device::Cpu;
        let (mut kv, mut index) = (
            KvCache::new_normal(2, 4096, 16),
            KvCache::new_normal(2, 4096, 16),
        );
        let (mut a, mut out) = (0, Vec::new());
        for &n in chunks {
            let pos: Vec<usize> = (a..a + n).collect();
            let cos_sin = rotary.compute_cos_sin(&planes(&pos, &dev)?, DType::F32)?;
            let mask = if n == 1 {
                AttentionMask::None
            } else {
                let m: Vec<f32> = (0..n)
                    .flat_map(|i| {
                        (0..a + n).map(move |t| if t <= a + i { 0.0 } else { f32::NEG_INFINITY })
                    })
                    .collect();
                AttentionMask::Custom(Tensor::from_vec(m, (n, a + n), &dev)?)
            };
            let x = u.narrow(1, a, n)?;
            out.push(if qsa {
                let batch = Batch::new(indexer.cfg, &[a], n, None, &dev)?;
                let store = Store {
                    kv: &mut kv,
                    index: &mut index,
                    paged: None,
                };
                forward(attn, indexer, &x, &mask, &cos_sin, &batch, store)?
            } else {
                attn.forward(&x, &mask, &cos_sin, &mut kv, None)?
            });
            a += n;
        }
        Tensor::cat(&out, 1)
    }

    /// Up to the width the layer is its dense attention, bit for bit, however the tokens arrive:
    /// the indexer's projections and index writes leave the attention alone.
    #[test]
    fn layer_within_width_is_dense_exactly() -> Result<()> {
        let dir = tempfile::tempdir().map_err(hanzo_ml::Error::msg)?;
        let layer = layer(dir.path())?;
        let width = LAYER_QSA.width();
        let mut rng = StdRng::seed_from_u64(0x7173_6108);
        let u = Tensor::from_vec(
            grid(&mut rng, width * HIDDEN, 64),
            (1, width, HIDDEN),
            &Device::Cpu,
        )?;
        for chunks in [vec![width], vec![5, 1, 5], vec![3, 4, 1, 1, 2]] {
            let got = run(&layer, &u, &chunks, true)?;
            let want = run(&layer, &u, &chunks, false)?;
            let gap = (got - want)?.abs()?.max_all()?.to_scalar::<f32>()?;
            assert_eq!(gap, 0.0, "chunks {chunks:?}");
        }
        Ok(())
    }

    /// Past the width, the layer equals attention restricted to each query's brute-force
    /// selection over the compressed keys of every group closed so far, however the tokens
    /// arrive: in one pass, or in chunks that split groups and cross the width, with single
    /// tokens between. The selection is the f64 reference's over the same projections, so the
    /// index's bookkeeping -- the open group's raw keys carried across chunks, each group closed
    /// once at its last token and roped at its first -- is what is under test, with the scores,
    /// the ranking and the attention.
    #[test]
    fn layer_equals_restricted_attention() -> Result<()> {
        let dev = Device::Cpu;
        let dir = tempfile::tempdir().map_err(hanzo_ml::Error::msg)?;
        let layer = layer(dir.path())?;
        let (attn, indexer, rotary) = &layer;
        let (heads, kv_heads, hd) = LAYER;
        let cfg = LAYER_QSA;
        let len = 37;
        let mut rng = StdRng::seed_from_u64(0x7173_6109);
        let u = Tensor::from_vec(grid(&mut rng, len * HIDDEN, 64), (1, len, HIDDEN), &dev)?;

        // The reference, from whole-sequence projections.
        let pos: Vec<usize> = (0..len).collect();
        let cos_sin = rotary.compute_cos_sin(&planes(&pos, &dev)?, DType::F32)?;
        let (q, k, v, gate) = attn.project(&u, &cos_sin)?;
        let (iq, raw) = indexer.project(&u, &cos_sin)?;
        let groups = len / cfg.ratio;
        let first: Vec<usize> = (0..groups).map(|j| j * cfg.ratio).collect();
        let kc = indexer.compress(
            &raw.get(0)?.narrow(0, 0, groups * cfg.ratio)?,
            &rotary.compute_cos_sin(&planes(&first, &dev)?, DType::F32)?,
        )?;
        let keys: Vec<Vec<f64>> = f64s(&kc)?.chunks(cfg.dim).map(<[f64]>::to_vec).collect();
        let iq = f64s(&iq)?;
        let rows = |t: &Tensor| f64s(&t.get(0)?.transpose(0, 1)?.contiguous()?);
        let (qr, kr, vr) = (rows(&q)?, rows(&k)?, rows(&v)?);
        let scale = 1.0 / (hd as f64).sqrt();
        let mut dropped = 0;
        let y: Vec<f32> = (0..len)
            .flat_map(|p| {
                let x = &iq[p * cfg.heads * cfg.dim..(p + 1) * cfg.heads * cfg.dim];
                let sel = reference::select(x, &keys, p, cfg.ratio, cfg.blocks);
                dropped += usize::from(sel.len() <= p);
                let qp = &qr[p * heads * hd..(p + 1) * heads * hd];
                reference::attend(qp, &kr, &vr, &sel, kv_heads, hd, scale)
            })
            .map(|x| x as f32)
            .collect();
        assert!(dropped > len / 2, "only {dropped} queries dropped a group");
        let want = attn.output(
            &Tensor::from_vec(y, (1, len, heads * hd), &dev)?,
            &gate,
            DType::F32,
        )?;
        let want = f64s(&want)?;

        for chunks in [vec![len], vec![13, 1, 1, 9, 6, 7], vec![2, 10, 1, 24]] {
            let got = run(&layer, &u, &chunks, true)?;
            within(&got, &want, 1e-5, &format!("chunks {chunks:?}"))?;
        }
        Ok(())
    }

    #[test]
    fn vulkan_u32_slot_mapping_with_pad_sentinel_decodes_lengths() -> Result<()> {
        let dev = Device::Cpu;
        let loc = dev.location();
        let mut meta = PagedAttentionInputMetadata::dummy(&dev)?;
        meta.block_size = Some(32);
        // Vulkan coerces I64 slot_mappings to U32 where _PAD_SLOT_ID (-1) is u32::MAX.
        meta.slot_mappings = std::collections::HashMap::from([(
            loc,
            Tensor::from_vec(
                vec![0u32, 1u32, u32::MAX, 4u32, u32::MAX, u32::MAX],
                (2, 3),
                &dev,
            )?,
        )]);
        meta.block_tables = Some(std::collections::HashMap::from([(
            loc,
            Tensor::from_vec(vec![0u32, 1u32], (2, 1), &dev)?,
        )]));
        let batch = Batch::new(LAYER_QSA, &[0, 0], 3, Some(&meta), &dev)?;
        assert_eq!(batch.spans, vec![(0, 2), (0, 1)]);
        Ok(())
    }

    #[test]
    fn batch_reconstructs_block_tables_from_flashinfer_csr_and_row0_cpu() -> Result<()> {
        let dev = Device::Cpu;
        let loc = dev.location();

        // 1. Multi-sequence FlashInfer decode (`block_tables = None`, CSR indptr/indices present,
        //    repeated 2x per sequence to simulate 2-token speculative verification).
        let mut meta_csr = PagedAttentionInputMetadata::dummy(&dev)?;
        meta_csr.block_size = Some(32);
        meta_csr.slot_mappings = std::collections::HashMap::from([(
            loc,
            Tensor::from_vec(vec![32i64, 33, 64, 65], (2, 2), &dev)?,
        )]);
        meta_csr.paged_kv_indptr = Some(std::collections::HashMap::from([(
            loc,
            Tensor::from_vec(vec![0i32, 2, 4, 5, 6], 5, &dev)?,
        )]));
        meta_csr.paged_kv_indices = Some(std::collections::HashMap::from([(
            loc,
            Tensor::from_vec(vec![7i32, 9, 7, 9, 12, 12, 0, 0], 8, &dev)?,
        )]));

        let batch_csr = Batch::new(LAYER_QSA, &[40, 20], 2, Some(&meta_csr), &dev)?;
        assert_eq!(
            batch_csr.tables,
            Some((vec![vec![7u32, 9u32], vec![12u32]], 32))
        );

        // 2. Single-sequence decode with cached CPU row0 block table (zero D2H copy path).
        let mut meta_row0 = PagedAttentionInputMetadata::dummy(&dev)?;
        meta_row0.block_size = Some(32);
        meta_row0.slot_mappings =
            std::collections::HashMap::from([(loc, Tensor::from_vec(vec![41i64], (1, 1), &dev)?)]);
        meta_row0.block_tables_row0_cpu = Some(std::sync::Arc::new(vec![3usize, 11usize]));

        let batch_row0 = Batch::new(LAYER_QSA, &[41], 1, Some(&meta_row0), &dev)?;
        assert_eq!(batch_row0.tables, Some((vec![vec![3u32, 11u32]], 32)));

        // 3. Multi-sequence decode (`B=4`) with plumbed CPU `slot_real_lens_cpu` and
        //    `block_tables_cpu`: must reconstruct `spans` and `tables` without reading
        //    `slot_mappings` or `block_tables` tensors (dummy 1-element `slot_mappings` would
        //    fail if touched).
        let mut meta_multi = PagedAttentionInputMetadata::dummy(&dev)?;
        meta_multi.block_size = Some(16);
        meta_multi.slot_real_lens_cpu = Some(vec![1, 1, 1, 1]);
        meta_multi.full_block_tables_cpu = Some(std::sync::Arc::new(vec![
            vec![0u32, 4],
            vec![1u32, 5, 9],
            vec![2u32],
            vec![3u32, 6],
        ]));
        let batch_multi = Batch::new(LAYER_QSA, &[17, 35, 7, 19], 1, Some(&meta_multi), &dev)?;
        assert_eq!(batch_multi.spans, vec![(17, 1), (35, 1), (7, 1), (19, 1)]);
        assert_eq!(
            batch_multi.tables,
            Some((vec![vec![0, 4], vec![1, 5, 9], vec![2], vec![3, 6]], 16))
        );
        Ok(())
    }

    #[test]
    fn decode_graph_batched_dense_controls_handles_mixed_closing_phases() -> Result<()> {
        let cfg = Config::new(4, 64, 4, 2048)?;
        let offsets = [1usize, 3, 4, 7, 10, 11, 15, 2047];
        let (prior, gpos, mask) = decode_graph_batched_dense_controls(cfg, &offsets);
        assert_eq!(mask, vec![0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0]);
        assert_eq!(gpos, vec![0, 0, 0, 4, 0, 8, 12, 2044]);
        assert_eq!(
            prior,
            vec![
                0, 0, 0, // pos=1 (open)
                0, 1, 2, // pos=3 (closes [0..=3])
                0, 0, 0, // pos=4 (open)
                4, 5, 6, // pos=7 (closes [4..=7])
                0, 0, 0, // pos=10 (open)
                8, 9, 10, // pos=11 (closes [8..=11])
                12, 13, 14, // pos=15 (closes [12..=15])
                2044, 2045, 2046, // pos=2047 (closes [2044..=2047])
            ]
        );
        let dense_mode = DecodeGraphMode::for_batched_step(cfg, &offsets, 128, 16);
        assert_eq!(dense_mode, DecodeGraphMode::DenseBatched);
        assert!(dense_mode.closes_group());
        assert_eq!(dense_mode.sparse_out_width(cfg), None);
        assert_eq!(dense_mode.cap_groups(), None);

        let mixed_offsets = [127usize, 2047, 8191, 16383];
        let sparse_mode = DecodeGraphMode::for_batched_step(cfg, &mixed_offsets, 1024, 16);
        assert_eq!(
            sparse_mode,
            DecodeGraphMode::SparseBatched { cap_groups: 4096 }
        );
        assert!(sparse_mode.closes_group());
        assert_eq!(sparse_mode.sparse_out_width(cfg), Some(4096));
        assert_eq!(sparse_mode.cap_groups(), Some(4096));
        assert_eq!(
            decode_graph_batched_sparse_step_words(cfg, &mixed_offsets),
            vec![
                32, 0, 0, // seq 0: visible_g=32 (dense)
                512, 0, 0, // seq 1: visible_g=512 (dense boundary)
                2048, 0, 0, // seq 2: visible_g=2048 (sparse)
                4096, 0, 0, // seq 3: visible_g=4096 (sparse)
                128, 2048, 8192, 16384, // ctx_lens
            ]
        );
        Ok(())
    }

    /// Standard paged caches stored as `F8E4M3` (`x = 16`) read back and dequantize with per-cache
    /// `k_scale`/`v_scale`, while FlashInfer HND continues to reject `F8E4M3`.
    #[test]
    fn fp8_paged_rows_dequantize_with_scales_and_match_reference() -> Result<()> {
        use float8::F8E4M3;

        let dev = Device::Cpu;
        let (blocks, heads, dim, size, x, len) =
            (6usize, 2usize, 32usize, 4usize, 16usize, 13usize);
        let table = [5u32, 1, 3, 0];
        let mut rng = StdRng::seed_from_u64(0x7173_61f8);
        // Include values > 240 so non-unit k_scale / v_scale are exercised distinctly.
        let k_raw: Vec<f32> = (0..len * heads * dim)
            .map(|_| rng.random_range(-360.0f32..360.0))
            .collect();
        let v_raw: Vec<f32> = (0..len * heads * dim)
            .map(|_| rng.random_range(-600.0f32..600.0))
            .collect();
        let k_scale_val = 360.0f32 / 240.0;
        let v_scale_val = 600.0f32 / 240.0;

        let n = blocks * heads * dim * size;
        let mut kc = vec![F8E4M3::NAN; n];
        let mut vc = vec![F8E4M3::NAN; n];
        for t in 0..len {
            let (b, o) = (table[t / size] as usize, t % size);
            for h in 0..heads {
                for d in 0..dim {
                    let src = (t * heads + h) * dim + d;
                    kc[(((b * heads + h) * (dim / x) + d / x) * size + o) * x + d % x] =
                        F8E4M3::from_f32(k_raw[src] / k_scale_val);
                    vc[((b * heads + h) * dim + d) * size + o] =
                        F8E4M3::from_f32(v_raw[src] / v_scale_val);
                }
            }
        }
        let kc_t = Tensor::from_vec(kc, (blocks, heads, dim / x, size, x), &dev)?;
        let vc_t = Tensor::from_vec(vc, (blocks, heads, dim, size), &dev)?;
        let ks_t = Tensor::new(k_scale_val, &dev)?;
        let vs_t = Tensor::new(v_scale_val, &dev)?;

        let tokens = [12u32, 0, 7, 3, 4, 11];
        let expected = |raw: &[f32], scale: f32, as_bf16: bool| -> Vec<f64> {
            (0..heads)
                .flat_map(|h| {
                    tokens.iter().flat_map(move |&t| {
                        raw[(t as usize * heads + h) * dim..(t as usize * heads + h + 1) * dim]
                            .iter()
                            .map(move |&v| {
                                let dq = F8E4M3::from_f32(v / scale).to_f32() * scale;
                                if as_bf16 {
                                    half::bf16::from_f32(dq).to_f64()
                                } else {
                                    f64::from(dq)
                                }
                            })
                    })
                })
                .collect()
        };

        let kv_pair = (kc_t, vc_t);
        for (target_dt, as_bf16) in [(DType::F32, false), (DType::BF16, true)] {
            let pair = Pair::paged_with_scales(
                &kv_pair,
                (Some(&ks_t), Some(&vs_t)),
                Some(target_dt),
                &table,
                None,
                size,
            )?;
            let at = pair.at(&tokens)?;
            let got_k = pair.keys(&at)?;
            let got_v = pair.values(&at)?;
            assert_eq!(got_k.dtype(), target_dt);
            assert_eq!(got_v.dtype(), target_dt);
            close(&got_k, &expected(&k_raw, k_scale_val, as_bf16), "fp8 keys")?;
            close(
                &got_v,
                &expected(&v_raw, v_scale_val, as_bf16),
                "fp8 values",
            )?;
        }

        // FlashInfer HND layout must still reject F8E4M3.
        let hnd = Tensor::zeros((blocks, heads, size, dim), DType::F8E4M3, &dev)?;
        assert!(Layout::of(&hnd, &hnd).is_err());
        Ok(())
    }

    /// Vulkan symmetric per-token Int8 (`U32`) paged KV caches (`[blocks, heads, size, wpt, 1]`
    /// and `[blocks, heads, size, wpt]`) resolve to `Layout::Int8Key`/`Int8Value` and dequantize
    /// selected tokens back to `F32` within the exact `1/254` symmetric int8 bound.
    #[test]
    fn paged_int8_qsa_cache_reads_and_dequantizes() -> Result<()> {
        let dev = Device::Cpu;
        let (blocks, heads, size, dim) = (2usize, 2usize, 4usize, 16usize);
        let wpt = hanzo_paged_attn::quant::words_per_token(dim);
        let mut k_buf = vec![0u32; blocks * heads * size * wpt];
        let mut v_buf = vec![0u32; blocks * heads * size * wpt];
        let mut ref_k = vec![0.0f32; blocks * heads * size * dim];
        let mut ref_v = vec![0.0f32; blocks * heads * size * dim];
        for b in 0..blocks {
            for h in 0..heads {
                for s in 0..size {
                    let k_row: Vec<f32> = (0..dim)
                        .map(|d| ((b * 31 + h * 17 + s * 7 + d) as f32 - 20.0) * 0.25)
                        .collect();
                    let v_row: Vec<f32> = (0..dim)
                        .map(|d| ((b * 13 + h * 11 + s * 5 + d) as f32 - 15.0) * 0.5)
                        .collect();
                    let flat_row = (b * heads + h) * size + s;
                    hanzo_paged_attn::quant::quantize_token(
                        &k_row,
                        &mut k_buf[flat_row * wpt..(flat_row + 1) * wpt],
                    );
                    hanzo_paged_attn::quant::quantize_token(
                        &v_row,
                        &mut v_buf[flat_row * wpt..(flat_row + 1) * wpt],
                    );
                    ref_k[flat_row * dim..(flat_row + 1) * dim].copy_from_slice(&k_row);
                    ref_v[flat_row * dim..(flat_row + 1) * dim].copy_from_slice(&v_row);
                }
            }
        }
        let k_cache = Tensor::from_vec(k_buf, (blocks, heads, size, wpt, 1), &dev)?;
        let v_cache = Tensor::from_vec(v_buf, (blocks, heads, size, wpt), &dev)?;
        assert_eq!(
            Layout::of(&k_cache, &v_cache)?,
            (Layout::Int8Key, Layout::Int8Value)
        );
        let table = [1u32, 0u32]; // logical block 0 -> phys 1, logical block 1 -> phys 0
        let kv_pair = (k_cache, v_cache);
        let pair =
            Pair::paged_with_scales(&kv_pair, (None, None), Some(DType::F32), &table, None, size)?;
        let tokens = [0u32, 3u32, 5u32, 7u32];
        let at = pair.at(&tokens)?;
        let k_got = pair.keys(&at)?.to_vec3::<f32>()?;
        let v_got = pair.values(&at)?.to_vec3::<f32>()?;
        for (ti, &tok) in tokens.iter().enumerate() {
            let phys_b = table[tok as usize / size] as usize;
            let off = tok as usize % size;
            for h in 0..heads {
                let flat_row = (phys_b * heads + h) * size + off;
                let rk = &ref_k[flat_row * dim..(flat_row + 1) * dim];
                let rv = &ref_v[flat_row * dim..(flat_row + 1) * dim];
                let amax_k = rk.iter().fold(0.0f32, |m, &x| m.max(x.abs())).max(1e-6);
                let amax_v = rv.iter().fold(0.0f32, |m, &x| m.max(x.abs())).max(1e-6);
                for d in 0..dim {
                    assert!(
                        (k_got[h][ti][d] - rk[d]).abs() / amax_k <= 1.0 / 254.0 + 1e-5,
                        "K mismatch at tok={tok} h={h} d={d}"
                    );
                    assert!(
                        (v_got[h][ti][d] - rv[d]).abs() / amax_v <= 1.0 / 254.0 + 1e-5,
                        "V mismatch at tok={tok} h={h} d={d}"
                    );
                }
            }
        }
        Ok(())
    }

    /// Packed `Q4` (4-bit RHT + group-64 Lloyd-Max) and `Q3` (3-bit Polar-16 K / Polar-128 V)
    /// `DType::U32` paged KV caches must resolve to their exact layouts via
    /// `PackedKvFormat::from_cache_shapes`, dequantize to `[heads, n, head_dim]` with high cosine
    /// similarity, and support the token-4 QSA group-close `Tensor::cat(&[&prior, &raw_2d], 0)`
    /// round-trip at `head_dim = 128` (`Q3 v_wpt = 15`, `Q4 wpt = 18`) and `head_dim = 256`
    /// without misrouting into Int8 `(wpt - 1) * 4`.
    #[test]
    fn paged_q4_and_q3_qsa_cache_reads_dequantizes_and_cats_group_close() -> Result<()> {
        fn cosine(a: &[f32], b: &[f32]) -> f32 {
            let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
            let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
            let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
            dot / (na * nb).max(1e-12)
        }

        let dev = Device::Cpu;
        let (blocks, size) = (2usize, 4usize);
        let table = [1u32, 0u32]; // logical block 0 -> phys 1, logical block 1 -> phys 0

        for &(heads, dim) in &[(1usize, 128usize), (2usize, 256usize)] {
            // Deterministic pseudo-Gaussian test vectors per (block, head, slot).
            let mut ref_k = vec![0.0f32; blocks * heads * size * dim];
            let mut ref_v = vec![0.0f32; blocks * heads * size * dim];
            for b in 0..blocks {
                for h in 0..heads {
                    for s in 0..size {
                        let flat_row = (b * heads + h) * size + s;
                        for d in 0..dim {
                            let tk = (b * 97 + h * 53 + s * 29 + d * 13 + 1) as f32;
                            let tv = (b * 89 + h * 47 + s * 23 + d * 17 + 3) as f32;
                            ref_k[flat_row * dim + d] = (tk * 0.31).sin() + 0.5 * (tk * 0.73).cos();
                            ref_v[flat_row * dim + d] = (tv * 0.27).cos() - 0.4 * (tv * 0.61).sin();
                        }
                    }
                }
            }

            // 1. Q4 (4-bit RHT + group-64 Lloyd-Max): key [nb, h, bs, wpt/2, 2], value [nb, h, bs, wpt]
            let q4_wpt = hanzo_paged_attn::kv_quant::q4_words_per_token(dim);
            if dim == 128 {
                assert_eq!(q4_wpt, 18);
            }
            let mut q4_k_buf = vec![0u32; blocks * heads * size * q4_wpt];
            let mut q4_v_buf = vec![0u32; blocks * heads * size * q4_wpt];
            for row in 0..(blocks * heads * size) {
                hanzo_paged_attn::kv_quant::q4_quantize_token(
                    &ref_k[row * dim..(row + 1) * dim],
                    true,
                    &mut q4_k_buf[row * q4_wpt..(row + 1) * q4_wpt],
                );
                hanzo_paged_attn::kv_quant::q4_quantize_token(
                    &ref_v[row * dim..(row + 1) * dim],
                    false,
                    &mut q4_v_buf[row * q4_wpt..(row + 1) * q4_wpt],
                );
            }
            let q4_k_buf_ref = q4_k_buf.clone();
            let q4_v_buf_ref = q4_v_buf.clone();
            let q4_k = Tensor::from_vec(q4_k_buf, (blocks, heads, size, q4_wpt / 2, 2), &dev)?;
            let q4_v = Tensor::from_vec(q4_v_buf, (blocks, heads, size, q4_wpt), &dev)?;
            assert_eq!(
                Layout::of(&q4_k, &q4_v)?,
                (Layout::Q4Key(dim), Layout::Q4Value(dim))
            );
            let q4_pair_t = (q4_k, q4_v);
            let q4_pair = Pair::paged_with_scales(
                &q4_pair_t,
                (None, None),
                Some(DType::F32),
                &table,
                None,
                size,
            )?;
            let tokens = [0u32, 1u32, 2u32, 5u32, 7u32];
            let at = q4_pair.at(&tokens)?;
            let k_got = q4_pair.keys(&at)?;
            let v_got = q4_pair.values(&at)?;
            assert_eq!(k_got.dims(), &[heads, tokens.len(), dim]);
            assert_eq!(v_got.dims(), &[heads, tokens.len(), dim]);
            let k_got_v = k_got.to_vec3::<f32>()?;
            let v_got_v = v_got.to_vec3::<f32>()?;
            for (ti, &tok) in tokens.iter().enumerate() {
                let phys_b = table[tok as usize / size] as usize;
                let off = tok as usize % size;
                for h in 0..heads {
                    let flat_row = (phys_b * heads + h) * size + off;
                    let rk = &ref_k[flat_row * dim..(flat_row + 1) * dim];
                    let rv = &ref_v[flat_row * dim..(flat_row + 1) * dim];
                    let mut exact_k = vec![0.0f32; dim];
                    let mut exact_v = vec![0.0f32; dim];
                    hanzo_paged_attn::kv_quant::q4_dequantize_token(
                        &q4_k_buf_ref[flat_row * q4_wpt..(flat_row + 1) * q4_wpt],
                        dim,
                        &mut exact_k,
                    );
                    hanzo_paged_attn::kv_quant::q4_dequantize_token(
                        &q4_v_buf_ref[flat_row * q4_wpt..(flat_row + 1) * q4_wpt],
                        dim,
                        &mut exact_v,
                    );
                    assert_eq!(
                        k_got_v[h][ti], exact_k,
                        "Q4 K must match q4_dequantize_token bit-for-bit"
                    );
                    assert_eq!(
                        v_got_v[h][ti], exact_v,
                        "Q4 V must match q4_dequantize_token bit-for-bit"
                    );
                    let ck = cosine(&k_got_v[h][ti], rk);
                    let cv = cosine(&v_got_v[h][ti], rv);
                    assert!(
                        ck > 0.98,
                        "Q4 K cosine too low ({ck:.4}) dim={dim} tok={tok}"
                    );
                    assert!(
                        cv > 0.98,
                        "Q4 V cosine too low ({cv:.4}) dim={dim} tok={tok}"
                    );
                }
            }

            // 2. Q3 (Polar-16 K / Polar-128 V): key [nb, h, bs, k_wpt, 1], value [nb, h, bs, v_wpt]
            let q3_kw = hanzo_paged_attn::kv_quant::q3_key_words_per_token(dim);
            let q3_vw = hanzo_paged_attn::kv_quant::q3_value_words_per_token(dim);
            if dim == 128 {
                assert_eq!(q3_kw, 9);
                assert_eq!(q3_vw, 15);
            }
            let mut q3_k_buf = vec![0u32; blocks * heads * size * q3_kw];
            let mut q3_v_buf = vec![0u32; blocks * heads * size * q3_vw];
            for row in 0..(blocks * heads * size) {
                hanzo_paged_attn::kv_quant::q3_quantize_key_token(
                    &ref_k[row * dim..(row + 1) * dim],
                    &mut q3_k_buf[row * q3_kw..(row + 1) * q3_kw],
                );
                hanzo_paged_attn::kv_quant::q3_quantize_value_token(
                    &ref_v[row * dim..(row + 1) * dim],
                    &mut q3_v_buf[row * q3_vw..(row + 1) * q3_vw],
                );
            }
            let q3_k_buf_ref = q3_k_buf.clone();
            let q3_v_buf_ref = q3_v_buf.clone();
            let q3_k = Tensor::from_vec(q3_k_buf, (blocks, heads, size, q3_kw, 1), &dev)?;
            let q3_v = Tensor::from_vec(q3_v_buf, (blocks, heads, size, q3_vw), &dev)?;
            assert_eq!(
                Layout::of(&q3_k, &q3_v)?,
                (Layout::Q3Key(dim), Layout::Q3Value(dim))
            );
            let q3_pair_t = (q3_k, q3_v);
            let q3_pair = Pair::paged_with_scales(
                &q3_pair_t,
                (None, None),
                Some(DType::F32),
                &table,
                None,
                size,
            )?;
            let at = q3_pair.at(&tokens)?;
            let k_got = q3_pair.keys(&at)?;
            let v_got = q3_pair.values(&at)?;
            assert_eq!(k_got.dims(), &[heads, tokens.len(), dim]);
            assert_eq!(v_got.dims(), &[heads, tokens.len(), dim]);
            let k_got_v = k_got.to_vec3::<f32>()?;
            let v_got_v = v_got.to_vec3::<f32>()?;
            for (ti, &tok) in tokens.iter().enumerate() {
                let phys_b = table[tok as usize / size] as usize;
                let off = tok as usize % size;
                for h in 0..heads {
                    let flat_row = (phys_b * heads + h) * size + off;
                    let rk = &ref_k[flat_row * dim..(flat_row + 1) * dim];
                    let rv = &ref_v[flat_row * dim..(flat_row + 1) * dim];
                    let mut exact_k = vec![0.0f32; dim];
                    let mut exact_v = vec![0.0f32; dim];
                    hanzo_paged_attn::kv_quant::q3_dequantize_key_token(
                        &q3_k_buf_ref[flat_row * q3_kw..(flat_row + 1) * q3_kw],
                        dim,
                        &mut exact_k,
                    );
                    hanzo_paged_attn::kv_quant::q3_dequantize_value_token(
                        &q3_v_buf_ref[flat_row * q3_vw..(flat_row + 1) * q3_vw],
                        dim,
                        &mut exact_v,
                    );
                    assert_eq!(
                        k_got_v[h][ti], exact_k,
                        "Q3 K must match q3_dequantize_key_token bit-for-bit"
                    );
                    assert_eq!(
                        v_got_v[h][ti], exact_v,
                        "Q3 V must match q3_dequantize_value_token bit-for-bit"
                    );
                    let ck = cosine(&k_got_v[h][ti], rk);
                    let cv = cosine(&v_got_v[h][ti], rv);
                    assert!(
                        ck > 0.85,
                        "Q3 K (Polar-16) cosine too low ({ck:.4}) dim={dim} tok={tok}"
                    );
                    assert!(
                        cv > 0.97,
                        "Q3 V (Polar-128) cosine too low ({cv:.4}) dim={dim} tok={tok}"
                    );
                }
            }

            // 3. Exact token-4 group-close regression (heads == 1, ratio == 4, dim == 128):
            //    gather prior [0, 1, 2] -> [3, 128] and cat with raw_2d [1, 128] -> [4, 128].
            if heads == 1 && dim == 128 {
                let raw_2d = Tensor::zeros((1, dim), DType::BF16, &dev)?;
                for (label, cache_pair) in [("Q4", &q4_pair_t), ("Q3", &q3_pair_t)] {
                    let idx_pair = Pair::paged_with_scales(
                        cache_pair,
                        (None, None),
                        Some(DType::BF16),
                        &table,
                        None,
                        size,
                    )?;
                    let prior = idx_pair
                        .values(&idx_pair.at(&[0u32, 1u32, 2u32])?)?
                        .squeeze(0)?;
                    assert_eq!(prior.dims(), &[3, dim], "{label} prior shape mismatch");
                    assert_eq!(prior.dtype(), DType::BF16);
                    let cat_keys = Tensor::cat(&[&prior, &raw_2d], 0)?;
                    assert_eq!(
                        cat_keys.dims(),
                        &[4, dim],
                        "{label} group-close cat shape mismatch"
                    );
                    // Also verify empty gather returns `[heads, 0, dim]`.
                    let empty = idx_pair.values(&idx_pair.at(&[])?)?;
                    assert_eq!(empty.dims(), &[1, 0, dim]);
                }
            }
        }

        // Unrecognized U32 packed shapes must fail cleanly instead of guessing Int8.
        let bad_k = Tensor::zeros((1, 1, 4, 7, 3), DType::U32, &dev)?;
        let bad_v = Tensor::zeros((1, 1, 4, 21), DType::U32, &dev)?;
        assert!(Layout::of(&bad_k, &bad_v).is_err());

        // Verify decode-graph packed-KV guard: dense non-closing B=1 stays graph-eligible,
        // while group-closing, sparse, and batched steps route eagerly.
        let cfg = Config {
            heads: 4,
            dim: 128,
            ratio: 4,
            blocks: 512,
        };
        assert!(!decode_graph_needs_packed_kv_read(cfg, &[0]));
        assert!(!decode_graph_needs_packed_kv_read(cfg, &[1]));
        assert!(!decode_graph_needs_packed_kv_read(cfg, &[2]));
        assert!(decode_graph_needs_packed_kv_read(cfg, &[3])); // closes group 0
        assert!(decode_graph_needs_packed_kv_read(cfg, &[cfg.width()])); // sparse
        assert!(decode_graph_needs_packed_kv_read(cfg, &[0, 1])); // batched B>1

        Ok(())
    }

    #[cfg(feature = "metal")]
    #[test]
    fn metal_paged_q4_and_q3_qsa_cache_group_close_roundtrip() -> Result<()> {
        let Ok(dev) = Device::new_metal(0) else {
            return Ok(());
        };
        let (blocks, heads, size, dim) = (2usize, 1usize, 4usize, 128usize);
        let table = [1u32, 0u32];
        let mut ref_v = vec![0.0f32; blocks * heads * size * dim];
        for (i, v) in ref_v.iter_mut().enumerate() {
            *v = ((i as f32) * 0.19).sin() + 0.3 * ((i as f32) * 0.43).cos();
        }
        let q3_kw = hanzo_paged_attn::kv_quant::q3_key_words_per_token(dim);
        let q3_vw = hanzo_paged_attn::kv_quant::q3_value_words_per_token(dim);
        let mut q3_k_buf = vec![0u32; blocks * heads * size * q3_kw];
        let mut q3_v_buf = vec![0u32; blocks * heads * size * q3_vw];
        for row in 0..(blocks * heads * size) {
            hanzo_paged_attn::kv_quant::q3_quantize_key_token(
                &ref_v[row * dim..(row + 1) * dim],
                &mut q3_k_buf[row * q3_kw..(row + 1) * q3_kw],
            );
            hanzo_paged_attn::kv_quant::q3_quantize_value_token(
                &ref_v[row * dim..(row + 1) * dim],
                &mut q3_v_buf[row * q3_vw..(row + 1) * q3_vw],
            );
        }
        let q3_k = Tensor::from_vec(q3_k_buf, (blocks, heads, size, q3_kw, 1), &dev)?;
        let q3_v = Tensor::from_vec(q3_v_buf, (blocks, heads, size, q3_vw), &dev)?;
        let pair_t = (q3_k, q3_v);
        let pair =
            Pair::paged_with_scales(&pair_t, (None, None), Some(DType::BF16), &table, None, size)?;
        let prior = pair.values(&pair.at(&[0u32, 1u32, 2u32])?)?.squeeze(0)?;
        let raw_2d = Tensor::zeros((1, dim), DType::BF16, &dev)?;
        let keys = Tensor::cat(&[&prior, &raw_2d], 0)?;
        assert_eq!(keys.dims(), &[4, dim]);
        Ok(())
    }
    /// dense (`<= width`, crossing group closes) and sparse (`> width`, reading back both FP8
    /// `index` compressed keys and FP8 `main` K/V rows) decode steps.
    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_fp8_qsa_paged_short_and_long_context_parity() -> Result<()> {
        use crate::models::quantized_qwen3_5_moe::PropsGGUF;
        use crate::paged_attention::PagedAttention;

        let Some(dev) = crate::models::zen_dsl::test_device::cuda(
            0,
            "cuda_fp8_qsa_paged_short_and_long_context_parity",
        )?
        else {
            return Ok(());
        };
        let dir = tempfile::tempdir().map_err(hanzo_ml::Error::msg)?;
        let (heads, kv_heads, hd) = (4usize, 2usize, 64usize);
        let qsa_cfg = Config {
            heads: 2,
            dim: 64,
            ratio: 4,
            blocks: 2,
        };
        // width = 2 * 4 + 3 = 11; 20 tokens tests prefill + dense decode + group closes + sparse.
        let total_len = 20usize;
        let prefill_len = 7usize;
        let block_size = 32usize;
        let num_blocks = 2usize;
        let hidden = 64usize;
        let rot = 16usize;

        let mut rng = StdRng::seed_from_u64(0x7173_61c0);
        let mut tensors = Vec::new();
        for (name, shape, shift) in [
            ("attn_q", vec![2 * heads * hd, hidden], 0.0f32),
            ("attn_k", vec![kv_heads * hd, hidden], 0.0),
            ("attn_v", vec![kv_heads * hd, hidden], 0.0),
            ("attn_output", vec![hidden, heads * hd], 0.0),
            ("attn_q_norm", vec![hd], 1.0),
            ("attn_k_norm", vec![hd], 1.0),
            (
                "indexer.q_proj",
                vec![qsa_cfg.heads * qsa_cfg.dim, hidden],
                0.0,
            ),
            ("indexer.k_proj", vec![qsa_cfg.dim, hidden], 0.0),
            ("indexer.q_norm", vec![qsa_cfg.dim], 1.0),
            ("indexer.k_norm", vec![qsa_cfg.dim], 1.0),
        ] {
            let n: usize = shape.iter().product();
            let scale = if shape.len() == 1 { 0.15 } else { 0.25 };
            let data: Vec<f32> = (0..n)
                .map(|_| shift + rng.random_range(-scale..scale))
                .collect();
            let t = QTensor::quantize(
                &Tensor::from_vec(data, shape, &Device::Cpu)?,
                GgmlDType::F32,
            )?;
            tensors.push((format!("blk.3.{name}.weight"), t));
        }
        let path = dir.path().join("qsa_fp8.gguf");
        let mut file = std::fs::File::create(&path).map_err(hanzo_ml::Error::msg)?;
        let arch_val = gguf_file::Value::String("zen6".into());
        gguf_file::write(
            &mut file,
            &[("general.architecture", &arch_val)],
            &tensors
                .iter()
                .map(|(n, t)| (n.as_str(), t))
                .collect::<Vec<_>>(),
        )?;

        let load_pair = || -> Result<(GatedFullAttention, Indexer, Qwen3VLRotaryEmbedding)> {
            let mut files = [std::fs::File::open(&path).map_err(hanzo_ml::Error::msg)?];
            let mut readers: Vec<&mut std::fs::File> = files.iter_mut().collect();
            let mut ct = Content::from_readers(&mut readers)?;
            let props = PropsGGUF {
                head_count: heads,
                head_count_kv: kv_heads,
                block_count: 4,
                embedding_length: hidden,
                rms_norm_eps: EPS,
                max_seq_len: 64,
                rope_freq_base: THETA,
                head_dim: hd,
                rot_dim: rot,
                mrope_section: vec![4, 2, 2],
                full_attention_interval: 4,
                conv_kernel: 4,
                head_k_dim: 4,
                head_v_dim: 4,
                num_k_heads: 1,
                num_v_heads: 1,
                num_experts: None,
                num_experts_per_tok: 0,
                moe_intermediate_size: 0,
                is_moe: false,
                nextn_predict_layers: 0,
            };
            let rotary = Qwen3VLRotaryEmbedding::new(THETA, rot, &dev, vec![4, 2, 2])?;
            let pa = PagedAttention::new(hd, &dev, None)?;
            let attn = GatedFullAttention::load(
                &mut ct,
                "blk.3",
                &props,
                Arc::new(rotary.clone()),
                Some(pa),
                &dev,
                DType::BF16,
            )?
            .qsa();
            let indexer = Indexer::from_gguf(&mut ct, "blk.3", qsa_cfg, EPS, &dev)?;
            Ok((attn, indexer, rotary))
        };

        let u_data: Vec<f32> = (0..total_len * hidden)
            .map(|_| rng.random_range(-0.6f32..0.6))
            .collect();
        let u_all =
            Tensor::from_vec(u_data, (1, total_len, hidden), &dev)?.to_dtype(DType::BF16)?;

        let run_paged = |cache_dtype: DType| -> Result<Vec<Vec<f32>>> {
            let (attn, indexer, rotary) = load_pair()?;
            let x = 16 / cache_dtype.size_in_bytes();
            let main_cache = (
                Tensor::zeros(
                    (num_blocks, kv_heads, hd / x, block_size, x),
                    cache_dtype,
                    &dev,
                )?,
                Tensor::zeros((num_blocks, kv_heads, hd, block_size), cache_dtype, &dev)?,
            );
            let index_cache = (
                Tensor::zeros(
                    (num_blocks, 1, qsa_cfg.dim / x, block_size, x),
                    cache_dtype,
                    &dev,
                )?,
                Tensor::zeros((num_blocks, 1, qsa_cfg.dim, block_size), cache_dtype, &dev)?,
            );
            let mut kv_dummy = KvCache::new_normal(2, 1, 1);
            let mut idx_dummy = KvCache::new_normal(2, 1, 1);
            let loc = dev.location();
            let mut outs = Vec::new();

            let mut steps: Vec<(usize, usize)> = vec![(0, prefill_len)];
            for pos in prefill_len..total_len {
                steps.push((pos, 1));
            }
            for (offset, seq) in steps {
                let u_step = u_all.narrow(1, offset, seq)?;
                let slots: Vec<i64> = (offset..offset + seq).map(|p| p as i64).collect();
                let mut meta = PagedAttentionInputMetadata::dummy(&dev)?;
                meta.block_size = Some(block_size);
                meta.is_first_prompt_chunk = offset == 0;
                meta.slot_mappings = std::collections::HashMap::from([(
                    loc,
                    Tensor::from_vec(slots, (1, seq), &dev)?,
                )]);
                let block_tbl = Tensor::from_vec(vec![0u32, 1u32], (1, num_blocks), &dev)?;
                meta.block_tables = Some(std::collections::HashMap::from([(loc, block_tbl)]));
                meta.block_tables_row0_cpu = Some(std::sync::Arc::new(vec![0usize, 1usize]));
                let ctx_len = (offset + seq) as u32;
                meta.context_lens = Some(std::collections::HashMap::from([(
                    loc,
                    Tensor::from_vec(vec![ctx_len], 1, &dev)?,
                )]));
                meta.max_context_len = Some(offset + seq);
                meta.paged_context_lens_cpu = Some(vec![offset + seq]);

                let mask = if seq > 1 {
                    let mut m = vec![0.0f32; seq * seq];
                    for r in 0..seq {
                        for c in (r + 1)..seq {
                            m[r * seq + c] = f32::NEG_INFINITY;
                        }
                    }
                    AttentionMask::Custom(
                        Tensor::from_vec(m, (1, 1, seq, seq), &dev)?.to_dtype(DType::BF16)?,
                    )
                } else {
                    AttentionMask::None
                };
                let pos_vec: Vec<u32> = (offset..offset + seq).map(|p| p as u32).collect();
                let planes = Tensor::from_vec(pos_vec.repeat(3), (3, 1, seq), &dev)?;
                let cos_sin = rotary.compute_cos_sin(&planes, DType::BF16)?;
                let batch = Batch::new(qsa_cfg, &[offset], seq, Some(&meta), &dev)?;
                let out = forward(
                    &attn,
                    &indexer,
                    &u_step,
                    &mask,
                    &cos_sin,
                    &batch,
                    Store {
                        kv: &mut kv_dummy,
                        index: &mut idx_dummy,
                        paged: Some((&main_cache, &index_cache, &meta)),
                    },
                )?;
                outs.push(out.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?);
            }
            Ok(outs)
        };

        let bf16_outs = run_paged(DType::BF16)?;
        let fp8_outs = run_paged(DType::F8E4M3)?;
        assert_eq!(bf16_outs.len(), fp8_outs.len());

        for (step_idx, (a, b)) in bf16_outs.iter().zip(&fp8_outs).enumerate() {
            let dot: f64 = a
                .iter()
                .zip(b)
                .map(|(&x, &y)| f64::from(x) * f64::from(y))
                .sum();
            let na: f64 = a.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>().sqrt();
            let nb: f64 = b.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>().sqrt();
            let cos = dot / (na * nb + 1e-12);
            let max_diff = a
                .iter()
                .zip(b)
                .map(|(&x, &y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            assert!(
                cos > 0.995 && max_diff < 0.15,
                "FP8 vs BF16 QSA parity failed at step {step_idx}: cos={cos:.6}, max_diff={max_diff:.6}"
            );
        }
        Ok(())
    }

    /// Live GPU Zen7-geometry parity + latency check: compares the zero-sync GPU sparse decode
    /// pipeline (`scores -> try_qsa_topk_expand -> try_qsa_gather_paged_kv -> attend_single_sparse`)
    /// against the legacy CPU-sync path (`to_vec2 -> top -> At::new -> Layout::rows -> mask ->
    /// softmax_pv`) at Zen7 `pp2048` geometry (`ctx=4617, blocks=512, ratio=4, H=16, H_kv=2, D=256`).
    #[cfg(any(feature = "cuda", feature = "rocm", feature = "metal"))]
    #[test]
    fn qsa_gpu_zero_sync_zen7_parity_and_speed() -> Result<()> {
        let dev = {
            #[cfg(feature = "cuda")]
            {
                Device::new_cuda(0)?
            }
            #[cfg(all(not(feature = "cuda"), feature = "rocm"))]
            {
                Device::new_rocm(0)?
            }
            #[cfg(all(not(feature = "cuda"), not(feature = "rocm"), feature = "metal"))]
            {
                Device::new_metal(0)?
            }
        };
        let cfg = Config::new(4, 64, 4, 2048)?;
        let ctx = 4617usize;
        let a = ctx - 1;
        let visible_g = cfg.visible(a);
        let tail_start = visible_g * cfg.ratio;
        let tail_len = (a + 1) - tail_start;
        let out_width = cfg.blocks * cfg.ratio + tail_len;
        let heads = 16usize;
        let kv_heads = 2usize;
        let head_dim = 256usize;
        let block_size = 16usize;
        let x_vec = 8usize;
        let num_blocks = ctx.div_ceil(block_size);
        let table: Vec<u32> = (0..num_blocks as u32).rev().collect();
        let table_gpu = Tensor::from_slice(&table, table.len(), &dev)?;

        let mut rng = StdRng::seed_from_u64(42);
        let iq = Tensor::from_vec(
            grid(&mut rng, cfg.heads * cfg.dim, 8),
            (1, cfg.heads, cfg.dim),
            &dev,
        )?
        .to_dtype(DType::BF16)?;
        let kc = Tensor::from_vec(
            grid(&mut rng, visible_g * cfg.dim, 8),
            (visible_g, cfg.dim),
            &dev,
        )?
        .to_dtype(DType::BF16)?;
        let q_seq = Tensor::from_vec(
            grid(&mut rng, heads * head_dim, 8),
            (heads, 1, head_dim),
            &dev,
        )?
        .to_dtype(DType::BF16)?;
        let k_cache = Tensor::from_vec(
            grid(
                &mut rng,
                num_blocks * kv_heads * (head_dim / x_vec) * block_size * x_vec,
                4,
            ),
            (num_blocks, kv_heads, head_dim / x_vec, block_size, x_vec),
            &dev,
        )?
        .to_dtype(DType::BF16)?;
        let v_cache = Tensor::from_vec(
            grid(&mut rng, num_blocks * kv_heads * head_dim * block_size, 4),
            (num_blocks, kv_heads, head_dim, block_size),
            &dev,
        )?
        .to_dtype(DType::BF16)?;

        let kv_pair = (k_cache, v_cache);
        let main = Pair::paged_with_scales(
            &kv_pair,
            (None, None),
            Some(DType::BF16),
            &table,
            Some(&table_gpu),
            block_size,
        )?;

        // 1. Legacy CPU-sync reference path
        let legacy_step = || -> Result<Tensor> {
            let s_gpu = scores(&iq, &kc)?;
            let s_host = s_gpu.to_vec2::<f32>()?;
            let kept = top(&s_host[0][..visible_g], cfg.blocks);
            let mut toks: Vec<u32> = kept
                .into_iter()
                .flat_map(|g| (g * cfg.ratio..(g + 1) * cfg.ratio).map(|t| t as u32))
                .collect();
            toks.extend((tail_start..=a).map(|t| t as u32));
            let at = At::new(&toks, Some((&table, block_size)), &dev)?;
            let At::Paged { block, offset, .. } = &at else {
                unreachable!()
            };
            let k_sel = Layout::Key.rows(&kv_pair.0, block, offset, None, Some(DType::BF16))?;
            let v_sel = Layout::Value.rows(&kv_pair.1, block, offset, None, Some(DType::BF16))?;
            let fold = heads / kv_heads;
            let mask = Tensor::zeros((fold, toks.len()), DType::F32, &dev)?;
            let qg = q_seq.contiguous()?.reshape((kv_heads, fold, head_dim))?;
            softmax_pv(&qg, &k_sel, &v_sel, &mask)?.reshape((heads, 1, head_dim))
        };

        // 2. New zero-sync GPU path
        let fast_step = || -> Result<Tensor> {
            let s_gpu = scores(&iq, &kc)?;
            let meta_t = Tensor::from_vec(
                vec![visible_g as u32, tail_start as u32, tail_len as u32],
                (3,),
                &dev,
            )?;
            let tokens_gpu = hanzo_ml::dflash2_qsa::try_qsa_topk_expand(
                &s_gpu, &meta_t, cfg.blocks, cfg.ratio, out_width,
            )?
            .expect("try_qsa_topk_expand must dispatch on GPU")
            .squeeze(0)?;
            let k_sel = main
                .try_rows_by_tokens(&tokens_gpu, true)?
                .expect("try_rows_by_tokens K must dispatch on GPU");
            let v_sel = main
                .try_rows_by_tokens(&tokens_gpu, false)?
                .expect("try_rows_by_tokens V must dispatch on GPU");
            attend_single_sparse(&q_seq, &k_sel, &v_sel, heads, kv_heads, head_dim)
        };

        let y_ref = legacy_step()?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let y_fast = fast_step()?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let max_diff = y_ref
            .iter()
            .zip(&y_fast)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 2e-2,
            "zero-sync GPU QSA decode max_diff={max_diff} vs legacy"
        );

        // Warmup + 20 timed iterations (10 QSA layers/token -> report both per-layer and 10-layer cost)
        for _ in 0..3 {
            let _ = legacy_step()?;
            let _ = fast_step()?;
        }
        dev.synchronize()?;
        let t0 = std::time::Instant::now();
        for _ in 0..20 {
            let _ = legacy_step()?;
        }
        dev.synchronize()?;
        let legacy_us = t0.elapsed().as_secs_f64() * 1e6 / 20.0;

        let t1 = std::time::Instant::now();
        for _ in 0..20 {
            let _ = fast_step()?;
        }
        dev.synchronize()?;
        let fast_us = t1.elapsed().as_secs_f64() * 1e6 / 20.0;
        eprintln!(
            "[QSA Zen7 ctx={ctx} GPU] max_diff={max_diff:.5} | legacy={legacy_us:.1} us/layer ({:.2} ms/10L) | zero_sync_gpu={fast_us:.1} us/layer ({:.2} ms/10L) | speedup={:.2}x",
            legacy_us * 10.0 / 1000.0,
            fast_us * 10.0 / 1000.0,
            legacy_us / fast_us
        );
        Ok(())
    }

    /// Zen7 Metal long-context prefill parity & speed: compares legacy `select` + F32 `softmax_pv`
    /// against dense-prefix Metal STEEL causal `sdpa` + fused masked Metal STEEL `sdpa` in `sparse`.
    #[cfg(feature = "metal")]
    #[test]
    fn qsa_metal_prefill_zen7_parity_and_speed() -> Result<()> {
        let Some(dev) = crate::models::zen_dsl::test_device::metal(
            0,
            "qsa_metal_prefill_zen7_parity_and_speed",
        )?
        else {
            return Ok(());
        };
        let cfg = Config {
            heads: 4,
            dim: 128,
            ratio: 4,
            blocks: 512,
        };
        let heads = 16usize;
        let kv_heads = 2usize;
        let head_dim = 256usize;
        let fold = heads / kv_heads;
        let scale = 1.0f32 / (head_dim as f32).sqrt();

        // Legacy F32 softmax_pv sparse helper (pre-optimization baseline).
        let legacy_sparse = |q: &Tensor, sel: &[Vec<u32>], main: &Pair| -> Result<Tensor> {
            let (h, n, hd) = q.dims3()?;
            let mut out = Vec::new();
            let mut i = 0;
            while i < n {
                let (mut tokens, mut kept, mut j) = (sel[i].clone(), sel[i].len(), i + 1);
                while j < n {
                    let merged = union(&tokens, &sel[j]);
                    let rows = j + 1 - i;
                    let area = rows * merged.len();
                    if merged.len() > UNION || area > LOGITS || area > 2 * (kept + sel[j].len()) {
                        break;
                    }
                    (tokens, kept, j) = (merged, kept + sel[j].len(), j + 1);
                }
                let rows = j - i;
                let width = tokens.len();
                let at = main.at(&tokens)?;
                let (k, v) = (main.keys(&at)?, main.values(&at)?);
                let mut mask = vec![0u8; rows * width];
                for (row, s) in mask.chunks_exact_mut(width).zip(&sel[i..j]) {
                    let mut c = 0;
                    for &t in s {
                        while tokens[c] != t {
                            c += 1;
                        }
                        row[c] = 1;
                    }
                }
                let mask = Tensor::from_vec(mask, (1, rows, width), q.device())?
                    .to_dtype(DType::F32)?
                    .affine(1e30, -1e30)?
                    .repeat((fold, 1, 1))?
                    .reshape((fold * rows, width))?;
                let qg =
                    q.narrow(1, i, rows)?
                        .contiguous()?
                        .reshape((kv_heads, fold * rows, hd))?;
                let y = softmax_pv(&qg, &k, &v, &mask)?;
                out.push(y.reshape((h, rows, hd))?);
                i = j;
            }
            Tensor::cat(&out, 1)
        };

        // 1. Parity test at seq=2641 (a=0) and chunked continuation (a=500, n=1800 crossing 2051).
        for (a, n) in [(0usize, 2641usize), (500usize, 1800usize)] {
            let total = a + n;
            let groups = total / cfg.ratio;
            let mut rng = StdRng::seed_from_u64(0x515A_0001 + a as u64);
            let iq = Tensor::from_vec(
                grid(&mut rng, n * cfg.heads * cfg.dim, 8),
                (n, cfg.heads, cfg.dim),
                &dev,
            )?
            .to_dtype(DType::BF16)?;
            let kc =
                Tensor::from_vec(grid(&mut rng, groups * cfg.dim, 8), (groups, cfg.dim), &dev)?
                    .to_dtype(DType::BF16)?;
            let q_seq = Tensor::from_vec(
                grid(&mut rng, heads * n * head_dim, 8),
                (heads, n, head_dim),
                &dev,
            )?
            .to_dtype(DType::BF16)?;
            let k_full = Tensor::from_vec(
                grid(&mut rng, kv_heads * total * head_dim, 4),
                (1, kv_heads, total, head_dim),
                &dev,
            )?
            .to_dtype(DType::BF16)?;
            let v_full = Tensor::from_vec(
                grid(&mut rng, kv_heads * total * head_dim, 4),
                (1, kv_heads, total, head_dim),
                &dev,
            )?
            .to_dtype(DType::BF16)?;
            let main = Pair::Eager(k_full.clone(), v_full.clone());

            let run_legacy = || -> Result<Tensor> {
                let pos: Vec<usize> = (a..a + n).collect();
                let sel = select(&iq, &kc, &pos, &cfg)?;
                legacy_sparse(&q_seq, &sel, &main)
            };
            let run_fast = || -> Result<Tensor> {
                let dense_n = (cfg.width() - a).min(n);
                let kv_len = a + dense_n;
                let k_dense = k_full.narrow(2, 0, kv_len)?.contiguous()?;
                let v_dense = v_full.narrow(2, 0, kv_len)?.contiguous()?;
                let q_dense = q_seq.narrow(1, 0, dense_n)?.unsqueeze(0)?.contiguous()?;
                let y_dense =
                    hanzo_nn::ops::sdpa(&q_dense, &k_dense, &v_dense, None, true, scale, 1.0)?
                        .squeeze(0)?;
                let sparse_n = n - dense_n;
                let y_sparse = try_sparse_prefill_gpu(
                    &q_seq.narrow(1, dense_n, sparse_n)?,
                    &iq.narrow(0, dense_n, sparse_n)?,
                    &kc,
                    &main,
                    a + dense_n,
                    &cfg,
                )?
                .expect("Metal fused QSA sparse prefill must dispatch");
                Tensor::cat(&[&y_dense, &y_sparse], 1)
            };

            let y_ref = run_legacy()?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let y_fast = run_fast()?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let max_diff = y_ref
                .iter()
                .zip(&y_fast)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 2e-2,
                "Metal QSA prefill (a={a}, n={n}) max_diff={max_diff}"
            );

            if a == 0 {
                // Warmup + timing at 2641
                let _ = run_legacy()?;
                let _ = run_fast()?;
                dev.synchronize()?;
                let t0 = std::time::Instant::now();
                let _ = run_legacy()?;
                dev.synchronize()?;
                let legacy_ms = t0.elapsed().as_secs_f64() * 1e3;

                let t1 = std::time::Instant::now();
                let _ = run_fast()?;
                dev.synchronize()?;
                let fast_ms = t1.elapsed().as_secs_f64() * 1e3;
                eprintln!(
                    "[QSA Zen7 Metal prefill seq={n}] max_diff={max_diff:.5} | legacy={legacy_ms:.1} ms/L ({:.0} ms/10L) | fused_metal={fast_ms:.1} ms/L ({:.0} ms/10L) | speedup={:.2}x",
                    legacy_ms * 10.0,
                    fast_ms * 10.0,
                    legacy_ms / fast_ms
                );
            }
        }

        // 2. Long-context timing breakdown at seq=10537 (a=0) with BOTH realistic correlated queries
        //    (nearby tokens share ~80% of top-512 groups, like real code/text) and uniform random queries.
        for (label, correlated) in [("correlated", true), ("random", false)] {
            let n = 10537usize;
            let groups = n / cfg.ratio;
            let mut rng = StdRng::seed_from_u64(0x515A_10537);
            let iq = if correlated {
                // Smoothly varying queries across 128-token windows to model real code/text locality.
                let base = Tensor::from_vec(
                    grid(&mut rng, (n.div_ceil(128)) * cfg.heads * cfg.dim, 8),
                    (n.div_ceil(128), 1, cfg.heads, cfg.dim),
                    &dev,
                )?;
                let rep = base
                    .repeat((1, 128, 1, 1))?
                    .reshape((n.div_ceil(128) * 128, cfg.heads, cfg.dim))?
                    .narrow(0, 0, n)?;
                let noise = (Tensor::from_vec(
                    grid(&mut rng, n * cfg.heads * cfg.dim, 8),
                    (n, cfg.heads, cfg.dim),
                    &dev,
                )? * 0.15)?;
                (rep + noise)?.to_dtype(DType::BF16)?
            } else {
                Tensor::from_vec(
                    grid(&mut rng, n * cfg.heads * cfg.dim, 8),
                    (n, cfg.heads, cfg.dim),
                    &dev,
                )?
                .to_dtype(DType::BF16)?
            };
            let kc =
                Tensor::from_vec(grid(&mut rng, groups * cfg.dim, 8), (groups, cfg.dim), &dev)?
                    .to_dtype(DType::BF16)?;
            let q_seq = Tensor::from_vec(
                grid(&mut rng, heads * n * head_dim, 8),
                (heads, n, head_dim),
                &dev,
            )?
            .to_dtype(DType::BF16)?;
            let k_full = Tensor::from_vec(
                grid(&mut rng, kv_heads * n * head_dim, 4),
                (1, kv_heads, n, head_dim),
                &dev,
            )?
            .to_dtype(DType::BF16)?;
            let v_full = Tensor::from_vec(
                grid(&mut rng, kv_heads * n * head_dim, 4),
                (1, kv_heads, n, head_dim),
                &dev,
            )?
            .to_dtype(DType::BF16)?;
            let main = Pair::Eager(k_full.clone(), v_full.clone());

            dev.synchronize()?;
            let t0 = std::time::Instant::now();
            let dense_n = cfg.width().min(n);
            let k_dense = k_full.narrow(2, 0, dense_n)?.contiguous()?;
            let v_dense = v_full.narrow(2, 0, dense_n)?.contiguous()?;
            let q_dense = q_seq.narrow(1, 0, dense_n)?.unsqueeze(0)?.contiguous()?;
            let _y_dense =
                hanzo_nn::ops::sdpa(&q_dense, &k_dense, &v_dense, None, true, scale, 1.0)?
                    .squeeze(0)?;
            dev.synchronize()?;
            let dense_ms = t0.elapsed().as_secs_f64() * 1e3;

            let t1 = std::time::Instant::now();
            let sparse_n = n - dense_n;
            let pos: Vec<usize> = (dense_n..n).collect();
            let sel = select(&iq.narrow(0, dense_n, sparse_n)?, &kc, &pos, &cfg)?;
            dev.synchronize()?;
            let select_ms = t1.elapsed().as_secs_f64() * 1e3;

            let t2 = std::time::Instant::now();
            let _y_legacy = legacy_sparse(&q_seq.narrow(1, dense_n, sparse_n)?, &sel, &main)?;
            dev.synchronize()?;
            let legacy_sparse_ms = t2.elapsed().as_secs_f64() * 1e3;

            let t3 = std::time::Instant::now();
            let top_groups = select_top_groups_gpu(
                &iq.narrow(0, dense_n, sparse_n)?,
                &kc,
                dense_n,
                sparse_n,
                &cfg,
            )?
            .expect("select_top_groups_gpu must dispatch");
            dev.synchronize()?;
            let topk_gpu_ms = t3.elapsed().as_secs_f64() * 1e3;

            let t4 = std::time::Instant::now();
            let y_metal = crate::metal::qsa::try_qsa_sparse_prefill_eager_metal(
                &q_seq.narrow(1, dense_n, sparse_n)?,
                &k_full,
                &v_full,
                &top_groups,
                cfg.ratio,
                dense_n,
            )?
            .expect("Metal fused QSA sparse prefill must dispatch");
            dev.synchronize()?;
            let kernel_ms = t4.elapsed().as_secs_f64() * 1e3;
            let metal_total_sparse_ms = topk_gpu_ms + kernel_ms;

            let diff = (&y_metal.to_dtype(DType::F32)? - &_y_legacy.to_dtype(DType::F32)?)?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?;
            assert!(
                diff < 2e-2,
                "Metal fused QSA sparse prefill ({label}) diff={diff}"
            );

            let legacy_total = dense_ms + select_ms + legacy_sparse_ms;
            let metal_total = dense_ms + metal_total_sparse_ms;
            eprintln!(
                "[QSA Zen7 seq={n} {label}] max_diff={diff:.5} | dense_2051={dense_ms:.1}ms | legacy={:.1}ms ({:.0}ms/10L) | topk_gpu={topk_gpu_ms:.1}ms + kernel={kernel_ms:.1}ms = {metal_total:.1}ms/L ({:.0}ms/10L) | speedup={:.2}x",
                legacy_total,
                legacy_total * 10.0,
                metal_total * 10.0,
                legacy_total / metal_total,
            );
        }
        Ok(())
    }

    #[cfg(feature = "rocm")]
    #[test]
    fn rocm_qsa_sparse_prefill_and_verify_parity_and_bench() -> Result<()> {
        let Some(dev) = crate::models::zen_dsl::test_device::rocm(
            0,
            "rocm_qsa_sparse_prefill_and_verify_parity_and_bench",
        )?
        else {
            return Ok(());
        };
        let cfg = Config {
            heads: 4,
            dim: 64,
            blocks: 512,
            ratio: 4,
        };
        let (heads, kv_heads, head_dim, block_size, x_vec) =
            (16usize, 2usize, 256usize, 32usize, 8usize);

        let make_paged = |k_eager: &Tensor,
                          v_eager: &Tensor,
                          total: usize|
         -> Result<(Tensor, Tensor, Vec<u32>, Tensor)> {
            let num_blocks = total.div_ceil(block_size);
            let pad_tokens = num_blocks * block_size;
            let k_pad = if pad_tokens > total {
                Tensor::cat(
                    &[
                        k_eager,
                        &Tensor::zeros(
                            (1, kv_heads, pad_tokens - total, head_dim),
                            k_eager.dtype(),
                            &dev,
                        )?,
                    ],
                    2,
                )?
            } else {
                k_eager.clone()
            };
            let v_pad = if pad_tokens > total {
                Tensor::cat(
                    &[
                        v_eager,
                        &Tensor::zeros(
                            (1, kv_heads, pad_tokens - total, head_dim),
                            v_eager.dtype(),
                            &dev,
                        )?,
                    ],
                    2,
                )?
            } else {
                v_eager.clone()
            };
            let table: Vec<u32> = (0..num_blocks as u32).rev().collect();
            let inv_order: Vec<u32> = (0..num_blocks as u32).rev().collect();
            let inv_t = Tensor::from_vec(inv_order, (num_blocks,), &dev)?;

            let chunks = head_dim / x_vec;
            let k_blk = k_pad
                .squeeze(0)?
                .reshape((kv_heads, num_blocks, block_size, chunks, x_vec))?
                .permute((1, 0, 3, 2, 4))?
                .contiguous()?
                .index_select(&inv_t, 0)?
                .contiguous()?;
            let v_blk = v_pad
                .squeeze(0)?
                .reshape((kv_heads, num_blocks, block_size, head_dim))?
                .permute((1, 0, 3, 2))?
                .contiguous()?
                .index_select(&inv_t, 0)?
                .contiguous()?;
            let bt_gpu = Tensor::from_slice(&table, table.len(), &dev)?;
            Ok((k_blk, v_blk, table, bt_gpu))
        };

        let cases: &[(&str, usize, usize, DType)] = &[
            ("prefill_2641_f16", 0, 2641, DType::F16),
            ("prefill_2641_bf16", 0, 2641, DType::BF16),
            ("prefill_4096_bf16", 0, 4096, DType::BF16),
            ("dflash_s8_off4096_f16", 4096, 8, DType::F16),
            ("dflash_s8_off4096_bf16", 4096, 8, DType::BF16),
            ("dflash_s16_off4096_bf16", 4096, 16, DType::BF16),
        ];
        for &(name, a, n, dtype) in cases {
            let total = a + n;
            let groups = total / cfg.ratio;
            let mut rng = StdRng::seed_from_u64(0xB0C1_0000 + total as u64 + n as u64);
            let iq = Tensor::from_vec(
                grid(&mut rng, n * cfg.heads * cfg.dim, 8),
                (n, cfg.heads, cfg.dim),
                &dev,
            )?
            .to_dtype(dtype)?;
            let kc =
                Tensor::from_vec(grid(&mut rng, groups * cfg.dim, 8), (groups, cfg.dim), &dev)?
                    .to_dtype(dtype)?;
            let q_seq = Tensor::from_vec(
                grid(&mut rng, heads * n * head_dim, 8),
                (heads, n, head_dim),
                &dev,
            )?
            .to_dtype(dtype)?;
            let k_full = Tensor::from_vec(
                grid(&mut rng, kv_heads * total * head_dim, 4),
                (1, kv_heads, total, head_dim),
                &dev,
            )?
            .to_dtype(dtype)?;
            let v_full = Tensor::from_vec(
                grid(&mut rng, kv_heads * total * head_dim, 4),
                (1, kv_heads, total, head_dim),
                &dev,
            )?
            .to_dtype(dtype)?;

            let main_eager = Pair::Eager(k_full.clone(), v_full.clone());
            let pos: Vec<usize> = (a..a + n).collect();
            let sel = select(&iq, &kc, &pos, &cfg)?;
            let y_ref = sparse(&q_seq, &sel, &main_eager, kv_heads)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;

            let y_eager = try_sparse_prefill_rocm(&q_seq, &iq, &kc, &main_eager, a, &cfg)?
                .expect("ROCm fused Eager QSA must dispatch")
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let max_diff_eager = y_ref
                .iter()
                .zip(&y_eager)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            let mean_diff_eager = y_ref
                .iter()
                .zip(&y_eager)
                .map(|(x, y)| (x - y).abs())
                .sum::<f32>()
                / y_ref.len() as f32;

            let (k_blk, v_blk, table, bt_gpu) = make_paged(&k_full, &v_full, total)?;
            let paged_kv = (k_blk, v_blk);
            let main_paged = Pair::paged_with_scales(
                &paged_kv,
                (None, None),
                Some(dtype),
                &table,
                Some(&bt_gpu),
                block_size,
            )?;
            let y_paged = try_sparse_prefill_rocm(&q_seq, &iq, &kc, &main_paged, a, &cfg)?
                .expect("ROCm fused Paged QSA must dispatch")
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let max_diff_paged = y_ref
                .iter()
                .zip(&y_paged)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            let max_diff_ep = y_eager
                .iter()
                .zip(&y_paged)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);

            let tol = match dtype {
                DType::F16 => 1e-3f32,
                DType::BF16 => 8e-3f32,
                _ => 1e-3f32,
            };
            assert!(
                max_diff_eager <= tol && mean_diff_eager < 1e-3,
                "ROCm Eager QSA ({name}): max_diff={max_diff_eager}, mean_diff={mean_diff_eager}"
            );
            assert_eq!(
                max_diff_ep, 0.0,
                "ROCm Eager vs Paged QSA ({name}) must be bit-identical, got max_diff={max_diff_ep}"
            );

            if matches!(
                name,
                "prefill_2641_bf16"
                    | "prefill_4096_bf16"
                    | "dflash_s8_off4096_bf16"
                    | "dflash_s16_off4096_bf16"
            ) {
                dev.synchronize()?;
                let t0 = std::time::Instant::now();
                let sel_b = select(&iq, &kc, &pos, &cfg)?;
                let _ = sparse(&q_seq, &sel_b, &main_paged, kv_heads)?;
                dev.synchronize()?;
                let legacy_ms = t0.elapsed().as_secs_f64() * 1e3;

                let _ = try_sparse_prefill_rocm(&q_seq, &iq, &kc, &main_paged, a, &cfg)?;
                dev.synchronize()?;
                let iters = if n <= 16 { 20 } else { 3 };
                let t1 = std::time::Instant::now();
                for _ in 0..iters {
                    let _ = try_sparse_prefill_rocm(&q_seq, &iq, &kc, &main_paged, a, &cfg)?;
                }
                dev.synchronize()?;
                let fused_paged_ms = (t1.elapsed().as_secs_f64() * 1e3) / iters as f64;

                let _ = try_sparse_prefill_rocm(&q_seq, &iq, &kc, &main_eager, a, &cfg)?;
                dev.synchronize()?;
                let t2 = std::time::Instant::now();
                for _ in 0..iters {
                    let _ = try_sparse_prefill_rocm(&q_seq, &iq, &kc, &main_eager, a, &cfg)?;
                }
                dev.synchronize()?;
                let fused_eager_ms = (t2.elapsed().as_secs_f64() * 1e3) / iters as f64;

                eprintln!(
                    "[QSA ROCm {name}] max_diff={max_diff_paged:.6} mean_diff={mean_diff_eager:.6} eager_vs_paged={max_diff_ep:.1} | legacy_paged={legacy_ms:.2} ms/L | fused_paged={fused_paged_ms:.2} ms/L ({:.2}x) | fused_eager={fused_eager_ms:.2} ms/L ({:.2}x)",
                    legacy_ms / fused_paged_ms,
                    legacy_ms / fused_eager_ms,
                );
            } else {
                eprintln!(
                    "[QSA ROCm {name}] max_diff={max_diff_paged:.6} mean_diff={mean_diff_eager:.6} eager_vs_paged={max_diff_ep:.1} PASS"
                );
            }
        }

        // Long-context seq=10537 parity & benchmark (Paged + Eager BF16)
        let n = 10537usize;
        let groups = n / cfg.ratio;
        let mut rng = StdRng::seed_from_u64(0xB0C1_10537);
        let iq = Tensor::from_vec(
            grid(&mut rng, n * cfg.heads * cfg.dim, 8),
            (n, cfg.heads, cfg.dim),
            &dev,
        )?
        .to_dtype(DType::BF16)?;
        let kc = Tensor::from_vec(grid(&mut rng, groups * cfg.dim, 8), (groups, cfg.dim), &dev)?
            .to_dtype(DType::BF16)?;
        let q_seq = Tensor::from_vec(
            grid(&mut rng, heads * n * head_dim, 8),
            (heads, n, head_dim),
            &dev,
        )?
        .to_dtype(DType::BF16)?;
        let k_full = Tensor::from_vec(
            grid(&mut rng, kv_heads * n * head_dim, 4),
            (1, kv_heads, n, head_dim),
            &dev,
        )?
        .to_dtype(DType::BF16)?;
        let v_full = Tensor::from_vec(
            grid(&mut rng, kv_heads * n * head_dim, 4),
            (1, kv_heads, n, head_dim),
            &dev,
        )?
        .to_dtype(DType::BF16)?;
        let (k_blk, v_blk, table, bt_gpu) = make_paged(&k_full, &v_full, n)?;
        let paged_kv = (k_blk, v_blk);
        let main_paged = Pair::paged_with_scales(
            &paged_kv,
            (None, None),
            Some(DType::BF16),
            &table,
            Some(&bt_gpu),
            block_size,
        )?;
        let main_eager = Pair::Eager(k_full.clone(), v_full.clone());

        let pos: Vec<usize> = (0..n).collect();
        dev.synchronize()?;
        let t0 = std::time::Instant::now();
        let sel = select(&iq, &kc, &pos, &cfg)?;
        let y_ref = sparse(&q_seq, &sel, &main_paged, kv_heads)?;
        dev.synchronize()?;
        let legacy_ms = t0.elapsed().as_secs_f64() * 1e3;

        let _ = try_sparse_prefill_rocm(&q_seq, &iq, &kc, &main_paged, 0, &cfg)?;
        dev.synchronize()?;
        let t1 = std::time::Instant::now();
        let y_paged = try_sparse_prefill_rocm(&q_seq, &iq, &kc, &main_paged, 0, &cfg)?
            .expect("ROCm fused Paged 10537 must dispatch");
        dev.synchronize()?;
        let fused_paged_ms = t1.elapsed().as_secs_f64() * 1e3;

        let _ = try_sparse_prefill_rocm(&q_seq, &iq, &kc, &main_eager, 0, &cfg)?;
        dev.synchronize()?;
        let t2 = std::time::Instant::now();
        let y_eager = try_sparse_prefill_rocm(&q_seq, &iq, &kc, &main_eager, 0, &cfg)?
            .expect("ROCm fused Eager 10537 must dispatch");
        dev.synchronize()?;
        let fused_eager_ms = t2.elapsed().as_secs_f64() * 1e3;

        let diff_vec = (&y_paged.to_dtype(DType::F32)? - &y_ref.to_dtype(DType::F32)?)?
            .abs()?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let max_diff = diff_vec.iter().copied().fold(0.0f32, f32::max);
        let mean_diff = diff_vec.iter().sum::<f32>() / diff_vec.len() as f32;
        let ep_diff = (&y_paged.to_dtype(DType::F32)? - &y_eager.to_dtype(DType::F32)?)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(
            max_diff <= 8e-3 && mean_diff < 1e-3,
            "10537 max_diff={max_diff} mean_diff={mean_diff}"
        );
        assert_eq!(ep_diff, 0.0, "10537 eager vs paged must be bit-identical");

        eprintln!(
            "[QSA ROCm prefill_10537_bf16] max_diff={max_diff:.6} mean_diff={mean_diff:.6} eager_vs_paged={ep_diff:.1} | legacy_paged={legacy_ms:.1} ms/L ({:.0} ms/10L) | fused_paged={fused_paged_ms:.1} ms/L ({:.0} ms/10L, {:.2}x) | fused_eager={fused_eager_ms:.1} ms/L ({:.0} ms/10L, {:.2}x)",
            legacy_ms * 10.0,
            fused_paged_ms * 10.0,
            legacy_ms / fused_paged_ms,
            fused_eager_ms * 10.0,
            legacy_ms / fused_eager_ms,
        );
        Ok(())
    }

    /// Zen7 CUDA zero-sync QSA sparse prefill & DFlash 2 verify parity + speed benchmark across:
    ///   - Eager BF16 & F16 (`seq = 2641, 4096, 10537` + chunked `a=500, n=1800` + verify `S=8, 16`)
    ///   - Paged Standard BF16 & `F8E4M3` FP8 with non-unit scales (`seq = 2641, 4096, 10537` + verify `S=8, 16`)
    ///   - Paged FlashInfer HND BF16 (`seq = 2641` + verify `S=8`)
    #[cfg(feature = "cuda")]
    #[test]
    fn qsa_cuda_prefill_and_verify_zen7_parity_and_speed() -> Result<()> {
        use float8::F8E4M3;
        use hanzo_ml::backend::BackendDevice;

        let Some(dev) = crate::models::zen_dsl::test_device::cuda(
            0,
            "qsa_cuda_prefill_and_verify_zen7_parity_and_speed",
        )?
        else {
            return Ok(());
        };
        let cuda_dev = dev.as_cuda_device()?;
        let cfg = Config {
            heads: 4,
            dim: 128,
            ratio: 4,
            blocks: 512,
        };
        let heads = 16usize;
        let kv_heads = 2usize;
        let head_dim = 256usize;
        let block_size = 32usize;

        // Helper to build shuffled paged Standard (BF16/F16 or F8E4M3) and HND caches from dense K/V.
        let build_paged_std = |k_f32: &[f32],
                               v_f32: &[f32],
                               total: usize,
                               dtype: DType,
                               k_scale: f32,
                               v_scale: f32,
                               rng: &mut StdRng|
         -> Result<(Tensor, Tensor, Vec<u32>, Tensor)> {
            let n_blks = total.div_ceil(block_size);
            let mut table: Vec<u32> = (0..n_blks as u32).collect();
            for i in (1..table.len()).rev() {
                let j = rng.random_range(0..=i);
                table.swap(i, j);
            }
            let table_gpu = Tensor::from_slice(&table, table.len(), &dev)?;
            let x_vec = if dtype == DType::F8E4M3 {
                16usize
            } else {
                8usize
            };
            let chunks = head_dim / x_vec;
            let k_elems = n_blks * kv_heads * chunks * block_size * x_vec;
            let v_elems = n_blks * kv_heads * head_dim * block_size;
            match dtype {
                DType::F8E4M3 => {
                    let mut kc = vec![F8E4M3::from_f32(0.0); k_elems];
                    let mut vc = vec![F8E4M3::from_f32(0.0); v_elems];
                    for h in 0..kv_heads {
                        for t in 0..total {
                            let pb = table[t / block_size] as usize;
                            let bo = t % block_size;
                            for d in 0..head_dim {
                                let src = (h * total + t) * head_dim + d;
                                let c = d / x_vec;
                                let r = d % x_vec;
                                kc[(((pb * kv_heads + h) * chunks + c) * block_size + bo)
                                    * x_vec
                                    + r] = F8E4M3::from_f32(k_f32[src] / k_scale);
                                vc[((pb * kv_heads + h) * head_dim + d) * block_size + bo] =
                                    F8E4M3::from_f32(v_f32[src] / v_scale);
                            }
                        }
                    }
                    let kt =
                        Tensor::from_vec(kc, (n_blks, kv_heads, chunks, block_size, x_vec), &dev)?;
                    let vt = Tensor::from_vec(vc, (n_blks, kv_heads, head_dim, block_size), &dev)?;
                    Ok((kt, vt, table, table_gpu))
                }
                DType::BF16 => {
                    let mut kc = vec![half::bf16::ZERO; k_elems];
                    let mut vc = vec![half::bf16::ZERO; v_elems];
                    for h in 0..kv_heads {
                        for t in 0..total {
                            let pb = table[t / block_size] as usize;
                            let bo = t % block_size;
                            for d in 0..head_dim {
                                let src = (h * total + t) * head_dim + d;
                                let c = d / x_vec;
                                let r = d % x_vec;
                                kc[(((pb * kv_heads + h) * chunks + c) * block_size + bo)
                                    * x_vec
                                    + r] = half::bf16::from_f32(k_f32[src]);
                                vc[((pb * kv_heads + h) * head_dim + d) * block_size + bo] =
                                    half::bf16::from_f32(v_f32[src]);
                            }
                        }
                    }
                    let kt =
                        Tensor::from_vec(kc, (n_blks, kv_heads, chunks, block_size, x_vec), &dev)?;
                    let vt = Tensor::from_vec(vc, (n_blks, kv_heads, head_dim, block_size), &dev)?;
                    Ok((kt, vt, table, table_gpu))
                }
                _ => unreachable!(),
            }
        };

        let build_paged_hnd = |k_f32: &[f32],
                               v_f32: &[f32],
                               total: usize,
                               rng: &mut StdRng|
         -> Result<(Tensor, Tensor, Vec<u32>, Tensor)> {
            let n_blks = total.div_ceil(block_size);
            let mut table: Vec<u32> = (0..n_blks as u32).collect();
            for i in (1..table.len()).rev() {
                let j = rng.random_range(0..=i);
                table.swap(i, j);
            }
            let table_gpu = Tensor::from_slice(&table, table.len(), &dev)?;
            let elems = n_blks * kv_heads * block_size * head_dim;
            let mut kc = vec![half::bf16::ZERO; elems];
            let mut vc = vec![half::bf16::ZERO; elems];
            for h in 0..kv_heads {
                for t in 0..total {
                    let pb = table[t / block_size] as usize;
                    let bo = t % block_size;
                    for d in 0..head_dim {
                        let src = (h * total + t) * head_dim + d;
                        let dst = ((pb * kv_heads + h) * block_size + bo) * head_dim + d;
                        kc[dst] = half::bf16::from_f32(k_f32[src]);
                        vc[dst] = half::bf16::from_f32(v_f32[src]);
                    }
                }
            }
            let kt = Tensor::from_vec(kc, (n_blks, kv_heads, block_size, head_dim), &dev)?;
            let vt = Tensor::from_vec(vc, (n_blks, kv_heads, block_size, head_dim), &dev)?;
            Ok((kt, vt, table, table_gpu))
        };

        // 1. Parity across Eager (BF16 & F16), Paged Std (BF16 & F8E4M3), Paged HND (BF16)
        //    covering prefill (`seq = 2641, 4096, 10537`), chunked (`a=500, n=1800`),
        //    and DFlash 2 verify (`a=4096, n=8` and `a=4096, n=16` via Split-KV).
        let cases: &[(&str, usize, usize, bool)] = &[
            ("prefill_2641", 0, 2641, true),
            ("chunked_500_1800", 500, 1800, false),
            ("prefill_4096", 0, 4096, true),
            ("verify_s8_at_4096", 4096, 8, true),
            ("verify_s16_at_4096", 4096, 16, true),
            ("prefill_10537", 0, 10537, true),
        ];

        for &(label, a, n, do_timing) in cases {
            let total = a + n;
            let groups = total / cfg.ratio;
            let mut rng = StdRng::seed_from_u64(0xC0DA_75A0 + total as u64 + n as u64);

            // For prefill starting before width, test the sparse tail `(a + dense_n .. a + n)` directly
            // (dense prefix `0..dense_n` uses FlashAttention). For `a >= cfg.width()` (verify),
            // test all `n` queries directly.
            let dense_n = if a < cfg.width() {
                (cfg.width() - a).min(n)
            } else {
                0
            };
            let sparse_start = a + dense_n;
            let sparse_n = n - dense_n;
            assert!(sparse_n > 0);

            let iq_f32 = grid(&mut rng, sparse_n * cfg.heads * cfg.dim, 8);
            let kc_f32 = grid(&mut rng, groups * cfg.dim, 8);
            let q_f32 = grid(&mut rng, heads * sparse_n * head_dim, 8);
            let k_f32 = grid(&mut rng, kv_heads * total * head_dim, 4);
            let v_f32 = grid(&mut rng, kv_heads * total * head_dim, 4);

            let iq_bf16 = Tensor::from_vec(iq_f32.clone(), (sparse_n, cfg.heads, cfg.dim), &dev)?
                .to_dtype(DType::BF16)?;
            let kc_bf16 =
                Tensor::from_vec(kc_f32.clone(), (groups, cfg.dim), &dev)?.to_dtype(DType::BF16)?;
            let q_bf16 = Tensor::from_vec(q_f32.clone(), (heads, sparse_n, head_dim), &dev)?
                .to_dtype(DType::BF16)?;
            let k_eager_bf16 =
                Tensor::from_vec(k_f32.clone(), (1, kv_heads, total, head_dim), &dev)?
                    .to_dtype(DType::BF16)?;
            let v_eager_bf16 =
                Tensor::from_vec(v_f32.clone(), (1, kv_heads, total, head_dim), &dev)?
                    .to_dtype(DType::BF16)?;
            let eager_pair = Pair::Eager(k_eager_bf16.clone(), v_eager_bf16.clone());

            let pos: Vec<usize> = (sparse_start..sparse_start + sparse_n).collect();

            // Reference: legacy CPU select + sparse on Eager BF16
            let sel_ref = select(&iq_bf16, &kc_bf16, &pos, &cfg)?;
            let y_ref_eager = sparse(&q_bf16, &sel_ref, &eager_pair, kv_heads)?;

            // Fast: fused zero-sync CUDA QSA on Eager BF16
            let y_cuda_eager = try_sparse_prefill_cuda(
                &q_bf16,
                &iq_bf16,
                &kc_bf16,
                &eager_pair,
                sparse_start,
                &cfg,
            )?
            .expect("CUDA fused QSA eager BF16 must dispatch");
            let diff_eager_bf16 = (&y_cuda_eager.to_dtype(DType::F32)?
                - &y_ref_eager.to_dtype(DType::F32)?)?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?;
            assert!(
                diff_eager_bf16 < 1e-3,
                "CUDA QSA Eager BF16 ({label}) max_diff={diff_eager_bf16}"
            );

            // Eager F16 parity on 2641 and verify S=8
            if label == "prefill_2641" || label == "verify_s8_at_4096" {
                let q_f16 = q_bf16.to_dtype(DType::F16)?;
                let k_f16 = k_eager_bf16.to_dtype(DType::F16)?;
                let v_f16 = v_eager_bf16.to_dtype(DType::F16)?;
                let eager_f16 = Pair::Eager(k_f16, v_f16);
                let y_ref_f16 = sparse(&q_f16, &sel_ref, &eager_f16, kv_heads)?;
                let y_cuda_f16 = try_sparse_prefill_cuda(
                    &q_f16,
                    &iq_bf16,
                    &kc_bf16,
                    &eager_f16,
                    sparse_start,
                    &cfg,
                )?
                .expect("CUDA fused QSA eager F16 must dispatch");
                let diff_f16 = (&y_cuda_f16.to_dtype(DType::F32)?
                    - &y_ref_f16.to_dtype(DType::F32)?)?
                    .abs()?
                    .max_all()?
                    .to_scalar::<f32>()?;
                assert!(
                    diff_f16 < 1e-3,
                    "CUDA QSA Eager F16 ({label}) max_diff={diff_f16}"
                );
            }

            // Paged Standard BF16 parity (all cases except 10537 to keep test fast)
            if label != "prefill_10537" {
                let (pk_bf16, pv_bf16, bt_bf16, bt_bf16_gpu) =
                    build_paged_std(&k_f32, &v_f32, total, DType::BF16, 1.0, 1.0, &mut rng)?;
                let kv_p = (pk_bf16, pv_bf16);
                let pair_p = Pair::paged_with_scales(
                    &kv_p,
                    (None, None),
                    Some(DType::BF16),
                    &bt_bf16,
                    Some(&bt_bf16_gpu),
                    block_size,
                )?;
                let y_cuda_pbf16 = try_sparse_prefill_cuda(
                    &q_bf16,
                    &iq_bf16,
                    &kc_bf16,
                    &pair_p,
                    sparse_start,
                    &cfg,
                )?
                .expect("CUDA fused QSA paged BF16 must dispatch");
                let diff_pbf16 = (&y_cuda_pbf16.to_dtype(DType::F32)?
                    - &y_ref_eager.to_dtype(DType::F32)?)?
                    .abs()?
                    .max_all()?
                    .to_scalar::<f32>()?;
                assert!(
                    diff_pbf16 < 1e-3,
                    "CUDA QSA Paged Std BF16 ({label}) max_diff={diff_pbf16}"
                );
            }

            // Paged HND BF16 parity on 2641 and verify S=8
            if label == "prefill_2641" || label == "verify_s8_at_4096" {
                let (hk, hv, bt_h, bt_h_gpu) = build_paged_hnd(&k_f32, &v_f32, total, &mut rng)?;
                let kv_h = (hk, hv);
                let pair_h = Pair::paged_with_scales(
                    &kv_h,
                    (None, None),
                    Some(DType::BF16),
                    &bt_h,
                    Some(&bt_h_gpu),
                    block_size,
                )?;
                let y_cuda_hnd = try_sparse_prefill_cuda(
                    &q_bf16,
                    &iq_bf16,
                    &kc_bf16,
                    &pair_h,
                    sparse_start,
                    &cfg,
                )?
                .expect("CUDA fused QSA paged HND BF16 must dispatch");
                let diff_hnd = (&y_cuda_hnd.to_dtype(DType::F32)?
                    - &y_ref_eager.to_dtype(DType::F32)?)?
                    .abs()?
                    .max_all()?
                    .to_scalar::<f32>()?;
                assert!(
                    diff_hnd < 1e-3,
                    "CUDA QSA Paged HND BF16 ({label}) max_diff={diff_hnd}"
                );
            }

            // Paged Standard F8E4M3 FP8 with non-unit k_scale & v_scale (PRODUCTION DGX PATH!)
            let k_scale_val = 1.45f32;
            let v_scale_val = 2.15f32;
            let (pk_fp8, pv_fp8, bt_fp8, bt_fp8_gpu) = build_paged_std(
                &k_f32,
                &v_f32,
                total,
                DType::F8E4M3,
                k_scale_val,
                v_scale_val,
                &mut rng,
            )?;
            let ks_t = Tensor::new(k_scale_val, &dev)?;
            let vs_t = Tensor::new(v_scale_val, &dev)?;
            let kv_fp8 = (pk_fp8, pv_fp8);
            // Reference with target_dtype=F32 so reference doesn't inject extra BF16 K/V quantization noise
            let pair_fp8_ref = Pair::paged_with_scales(
                &kv_fp8,
                (Some(&ks_t), Some(&vs_t)),
                Some(DType::F32),
                &bt_fp8,
                Some(&bt_fp8_gpu),
                block_size,
            )?;
            let pair_fp8_bf16 = Pair::paged_with_scales(
                &kv_fp8,
                (Some(&ks_t), Some(&vs_t)),
                Some(DType::BF16),
                &bt_fp8,
                Some(&bt_fp8_gpu),
                block_size,
            )?;
            let y_ref_fp8 = sparse(&q_bf16, &sel_ref, &pair_fp8_ref, kv_heads)?;
            let y_cuda_fp8 = try_sparse_prefill_cuda(
                &q_bf16,
                &iq_bf16,
                &kc_bf16,
                &pair_fp8_bf16,
                sparse_start,
                &cfg,
            )?
            .expect("CUDA fused QSA paged FP8 must dispatch");
            let diff_fp8 = (&y_cuda_fp8.to_dtype(DType::F32)?
                - &y_ref_fp8.to_dtype(DType::F32)?)?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?;
            assert!(
                diff_fp8 < 1e-3,
                "CUDA QSA Paged Std FP8 ({label}) max_diff={diff_fp8}"
            );

            if do_timing {
                let iters = if sparse_n <= 16 { 20usize } else { 3usize };
                // Warmup both paths
                let _ = sparse(
                    &q_bf16,
                    &select(&iq_bf16, &kc_bf16, &pos, &cfg)?,
                    &pair_fp8_bf16,
                    kv_heads,
                )?;
                let _ = try_sparse_prefill_cuda(
                    &q_bf16,
                    &iq_bf16,
                    &kc_bf16,
                    &eager_pair,
                    sparse_start,
                    &cfg,
                )?;
                let _ = try_sparse_prefill_cuda(
                    &q_bf16,
                    &iq_bf16,
                    &kc_bf16,
                    &pair_fp8_bf16,
                    sparse_start,
                    &cfg,
                )?;
                cuda_dev.synchronize()?;

                let t_leg = std::time::Instant::now();
                for _ in 0..iters {
                    let s_l = select(&iq_bf16, &kc_bf16, &pos, &cfg)?;
                    let _ = sparse(&q_bf16, &s_l, &pair_fp8_bf16, kv_heads)?;
                }
                cuda_dev.synchronize()?;
                let legacy_ms = t_leg.elapsed().as_secs_f64() * 1e3 / iters as f64;

                let t_ea = std::time::Instant::now();
                for _ in 0..iters {
                    let _ = try_sparse_prefill_cuda(
                        &q_bf16,
                        &iq_bf16,
                        &kc_bf16,
                        &eager_pair,
                        sparse_start,
                        &cfg,
                    )?;
                }
                cuda_dev.synchronize()?;
                let cuda_eager_ms = t_ea.elapsed().as_secs_f64() * 1e3 / iters as f64;

                let t_fp8 = std::time::Instant::now();
                for _ in 0..iters {
                    let _ = try_sparse_prefill_cuda(
                        &q_bf16,
                        &iq_bf16,
                        &kc_bf16,
                        &pair_fp8_bf16,
                        sparse_start,
                        &cfg,
                    )?;
                }
                cuda_dev.synchronize()?;
                let cuda_fp8_ms = t_fp8.elapsed().as_secs_f64() * 1e3 / iters as f64;

                eprintln!(
                    "[QSA Zen7 CUDA {label:18} sparse_n={sparse_n:5}] diff_bf16={diff_eager_bf16:.6} diff_fp8={diff_fp8:.6} | legacy_fp8={legacy_ms:7.2}ms/L ({:6.1}ms/10L) | cuda_eager={cuda_eager_ms:6.2}ms/L ({:.2}x) | cuda_paged_fp8={cuda_fp8_ms:6.2}ms/L ({:5.1}ms/10L, {:.2}x)",
                    legacy_ms * 10.0,
                    legacy_ms / cuda_eager_ms,
                    cuda_fp8_ms * 10.0,
                    legacy_ms / cuda_fp8_ms,
                );
            } else {
                eprintln!(
                    "[QSA Zen7 CUDA {label:18} sparse_n={sparse_n:5}] diff_bf16={diff_eager_bf16:.6} diff_fp8={diff_fp8:.6} PASS"
                );
            }
        }
        Ok(())
    }

    /// Live Metal parity + speedup benchmark for `Pair::Paged` QSA sparse prefill (`Layout::Key`/`Value`,
    /// `Layout::Hnd`, and `F8E4M3`) across `seq = 2641, 4096, 10537` and `S = 8, 16` DFlash-2 verify
    /// at `offset = 4096`.
    #[cfg(feature = "metal")]
    #[test]
    fn metal_paged_qsa_sparse_prefill_parity_and_bench() -> Result<()> {
        let Ok(dev) = Device::new_metal(0) else {
            return Ok(());
        };
        let cfg = Config::new(4, 128, 4, 2048)?;
        let heads = 16usize;
        let kv_heads = 2usize;
        let head_dim = 256usize;
        let block_size = 16usize;

        let pack_paged = |k_src: &[f32],
                          v_src: &[f32],
                          total: usize,
                          dt: DType,
                          hnd: bool|
         -> Result<(Tensor, Tensor, Vec<u32>, Tensor)> {
            let num_blocks = total.div_ceil(block_size);
            let table: Vec<u32> = (0..num_blocks)
                .map(|i| ((i * 7 + 3) % num_blocks) as u32)
                .collect();
            let table_gpu = Tensor::from_slice(&table, table.len(), &dev)?;
            if hnd {
                let mut kb = vec![0.0f32; num_blocks * kv_heads * block_size * head_dim];
                let mut vb = vec![0.0f32; num_blocks * kv_heads * block_size * head_dim];
                for h in 0..kv_heads {
                    for tok in 0..total {
                        let blk = table[tok / block_size] as usize;
                        let off = tok % block_size;
                        let dst = ((blk * kv_heads + h) * block_size + off) * head_dim;
                        let src = (h * total + tok) * head_dim;
                        kb[dst..dst + head_dim].copy_from_slice(&k_src[src..src + head_dim]);
                        vb[dst..dst + head_dim].copy_from_slice(&v_src[src..src + head_dim]);
                    }
                }
                let k_t = Tensor::from_vec(kb, (num_blocks, kv_heads, block_size, head_dim), &dev)?
                    .to_dtype(dt)?;
                let v_t = Tensor::from_vec(vb, (num_blocks, kv_heads, block_size, head_dim), &dev)?
                    .to_dtype(dt)?;
                Ok((k_t, v_t, table, table_gpu))
            } else {
                let x_vec = if dt == DType::F8E4M3 { 16usize } else { 8usize };
                let chunks = head_dim / x_vec;
                let mut kb = vec![0.0f32; num_blocks * kv_heads * chunks * block_size * x_vec];
                let mut vb = vec![0.0f32; num_blocks * kv_heads * head_dim * block_size];
                for h in 0..kv_heads {
                    for tok in 0..total {
                        let blk = table[tok / block_size] as usize;
                        let off = tok % block_size;
                        let src = (h * total + tok) * head_dim;
                        for d in 0..head_dim {
                            let k_idx = (((blk * kv_heads + h) * chunks + d / x_vec) * block_size
                                + off)
                                * x_vec
                                + (d % x_vec);
                            let v_idx = ((blk * kv_heads + h) * head_dim + d) * block_size + off;
                            kb[k_idx] = k_src[src + d];
                            vb[v_idx] = v_src[src + d];
                        }
                    }
                }
                let k_t = Tensor::from_vec(
                    kb,
                    (num_blocks, kv_heads, chunks, block_size, x_vec),
                    &Device::Cpu,
                )?
                .to_dtype(dt)?
                .to_device(&dev)?;
                let v_t = Tensor::from_vec(
                    vb,
                    (num_blocks, kv_heads, head_dim, block_size),
                    &Device::Cpu,
                )?
                .to_dtype(dt)?
                .to_device(&dev)?;
                Ok((k_t, v_t, table, table_gpu))
            }
        };

        for &(a, n) in &[(0usize, 2200usize), (4096usize, 16usize)] {
            let total = a + n;
            let groups = total / cfg.ratio;
            let mut rng = StdRng::seed_from_u64(0x9A6E_0001 + a as u64);
            let iq_f32 = grid(&mut rng, n * cfg.heads * cfg.dim, 8);
            let kc_f32 = grid(&mut rng, groups * cfg.dim, 8);
            let q_f32 = grid(&mut rng, heads * n * head_dim, 8);
            let k_f32 = grid(&mut rng, kv_heads * total * head_dim, 4);
            let v_f32 = grid(&mut rng, kv_heads * total * head_dim, 4);

            for &(label, q_dt, kv_dt, hnd, tol) in &[
                ("std_f16", DType::F16, DType::F16, false, 1e-3f32),
                ("std_bf16", DType::BF16, DType::BF16, false, 1e-2f32),
                ("hnd_bf16", DType::BF16, DType::BF16, true, 1e-2f32),
                ("std_fp8_bf16", DType::BF16, DType::F8E4M3, false, 1e-2f32),
            ] {
                let iq = Tensor::from_vec(iq_f32.clone(), (n, cfg.heads, cfg.dim), &dev)?
                    .to_dtype(q_dt)?;
                let kc =
                    Tensor::from_vec(kc_f32.clone(), (groups, cfg.dim), &dev)?.to_dtype(q_dt)?;
                let q_seq =
                    Tensor::from_vec(q_f32.clone(), (heads, n, head_dim), &dev)?.to_dtype(q_dt)?;
                let (k_p, v_p, table, table_gpu) = pack_paged(&k_f32, &v_f32, total, kv_dt, hnd)?;
                let k_scale = (kv_dt == DType::F8E4M3)
                    .then(|| Tensor::from_vec(vec![0.75f32], (1,), &dev))
                    .transpose()?;
                let v_scale = (kv_dt == DType::F8E4M3)
                    .then(|| Tensor::from_vec(vec![1.25f32], (1,), &dev))
                    .transpose()?;
                let kv_pair = (k_p, v_p);
                let main = if hnd {
                    Pair::Paged {
                        k: &kv_pair.0,
                        v: &kv_pair.1,
                        k_scale: k_scale.as_ref(),
                        v_scale: v_scale.as_ref(),
                        target_dtype: Some(q_dt),
                        layout: (Layout::Hnd, Layout::Hnd),
                        table: &table,
                        table_gpu: Some(&table_gpu),
                        size: block_size,
                    }
                } else {
                    Pair::paged_with_scales(
                        &kv_pair,
                        (k_scale.as_ref(), v_scale.as_ref()),
                        Some(q_dt),
                        &table,
                        Some(&table_gpu),
                        block_size,
                    )?
                };

                let pos: Vec<usize> = (a..a + n).collect();
                let sel = select(&iq, &kc, &pos, &cfg)?;
                let y_ref = sparse(&q_seq, &sel, &main, kv_heads)?
                    .to_dtype(DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;

                let y_fast = if a < cfg.width() {
                    let dense_n = (cfg.width() - a).min(n);
                    let y_dense =
                        try_dense_prefix_gpu(&q_seq, &main, a, dense_n, heads, kv_heads, head_dim)?
                            .expect("try_dense_prefix_gpu must dispatch on Metal");
                    let sparse_n = n - dense_n;
                    let y_sparse = try_sparse_prefill_gpu(
                        &q_seq.narrow(1, dense_n, sparse_n)?,
                        &iq.narrow(0, dense_n, sparse_n)?,
                        &kc,
                        &main,
                        a + dense_n,
                        &cfg,
                    )?
                    .expect("try_sparse_prefill_gpu must dispatch for Pair::Paged");
                    Tensor::cat(&[&y_dense, &y_sparse], 1)?
                } else {
                    try_sparse_prefill_gpu(&q_seq, &iq, &kc, &main, a, &cfg)?
                        .expect("try_sparse_prefill_gpu must dispatch for Pair::Paged")
                }
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;

                let max_diff = y_ref
                    .iter()
                    .zip(&y_fast)
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0f32, f32::max);
                eprintln!(
                    "[QSA Paged Parity {label} a={a} n={n}] max_diff={max_diff:.6} (tol={tol})"
                );
                assert!(
                    max_diff < tol,
                    "Metal paged QSA parity failed ({label} a={a} n={n}): max_diff={max_diff} >= {tol}"
                );
            }
        }

        for &(label, a, n, iters) in &[
            ("prefill_2641", 0usize, 2641usize, 2usize),
            ("prefill_4096", 0usize, 4096usize, 2usize),
            ("prefill_10537", 0usize, 10537usize, 1usize),
            ("dflash2_verify_S8_off4096", 4096usize, 8usize, 10usize),
            ("dflash2_verify_S16_off4096", 4096usize, 16usize, 10usize),
        ] {
            let total = a + n;
            let groups = total / cfg.ratio;
            let mut rng = StdRng::seed_from_u64(0x9A6E_BEEF + (total as u64));
            let iq = {
                let base = Tensor::from_vec(
                    grid(&mut rng, n.div_ceil(128) * cfg.heads * cfg.dim, 8),
                    (n.div_ceil(128), 1, cfg.heads, cfg.dim),
                    &dev,
                )?;
                let rep = base
                    .repeat((1, 128, 1, 1))?
                    .reshape((n.div_ceil(128) * 128, cfg.heads, cfg.dim))?
                    .narrow(0, 0, n)?;
                let noise = (Tensor::from_vec(
                    grid(&mut rng, n * cfg.heads * cfg.dim, 8),
                    (n, cfg.heads, cfg.dim),
                    &dev,
                )? * 0.15)?;
                (rep + noise)?.to_dtype(DType::BF16)?
            };
            let kc =
                Tensor::from_vec(grid(&mut rng, groups * cfg.dim, 8), (groups, cfg.dim), &dev)?
                    .to_dtype(DType::BF16)?;
            let q_seq = Tensor::from_vec(
                grid(&mut rng, heads * n * head_dim, 8),
                (heads, n, head_dim),
                &dev,
            )?
            .to_dtype(DType::BF16)?;
            let k_f32 = grid(&mut rng, kv_heads * total * head_dim, 4);
            let v_f32 = grid(&mut rng, kv_heads * total * head_dim, 4);
            let (k_p, v_p, table, table_gpu) =
                pack_paged(&k_f32, &v_f32, total, DType::BF16, false)?;
            let kv_pair = (k_p, v_p);
            let main = Pair::paged_with_scales(
                &kv_pair,
                (None, None),
                Some(DType::BF16),
                &table,
                Some(&table_gpu),
                block_size,
            )?;

            let run_legacy = || -> Result<Tensor> {
                let pos: Vec<usize> = (a..a + n).collect();
                let sel = select(&iq, &kc, &pos, &cfg)?;
                sparse(&q_seq, &sel, &main, kv_heads)
            };
            let run_fast = || -> Result<Tensor> {
                if a < cfg.width() {
                    let dense_n = (cfg.width() - a).min(n);
                    let y_dense =
                        try_dense_prefix_gpu(&q_seq, &main, a, dense_n, heads, kv_heads, head_dim)?
                            .expect("dense prefix");
                    let sparse_n = n - dense_n;
                    let y_sparse = try_sparse_prefill_gpu(
                        &q_seq.narrow(1, dense_n, sparse_n)?,
                        &iq.narrow(0, dense_n, sparse_n)?,
                        &kc,
                        &main,
                        a + dense_n,
                        &cfg,
                    )?
                    .expect("paged metal sparse");
                    Tensor::cat(&[&y_dense, &y_sparse], 1)
                } else {
                    Ok(try_sparse_prefill_gpu(&q_seq, &iq, &kc, &main, a, &cfg)?
                        .expect("paged metal sparse"))
                }
            };

            let y_ref = run_legacy()?;
            let y_fast = run_fast()?;
            dev.synchronize()?;
            let diff = (&y_ref.to_dtype(DType::F32)? - &y_fast.to_dtype(DType::F32)?)?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?;
            assert!(diff < 2e-2, "{label} parity diff={diff}");

            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                let _ = run_legacy()?;
            }
            dev.synchronize()?;
            let legacy_ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;

            let t1 = std::time::Instant::now();
            for _ in 0..iters {
                let _ = run_fast()?;
            }
            dev.synchronize()?;
            let fast_ms = t1.elapsed().as_secs_f64() * 1e3 / iters as f64;

            eprintln!(
                "[QSA Paged Bench {label}] max_diff={diff:.5} | BEFORE(legacy)={legacy_ms:.2} ms/L ({:.1} ms/10L) | AFTER(fused_paged)={fast_ms:.2} ms/L ({:.1} ms/10L) | speedup={:.2}x",
                legacy_ms * 10.0,
                fast_ms * 10.0,
                legacy_ms / fast_ms,
            );
        }
        Ok(())
    }

    #[test]
    fn decode_graph_mode_and_step_words_cover_width_and_group_close_boundary() -> Result<()> {
        // Production Zen7 QSA geometry: heads=4, dim=128, ratio=4, top_k=2048 -> blocks=512, width=2051.
        let cfg = Config::new(4, 128, 4, 2048)?;
        assert_eq!(cfg.width(), 2051);
        let block_size = 16usize;
        let table_blocks = 144usize; // 2304 tokens (bucketed multiple of 256)

        for offset in 2044..2060usize {
            let mode = DecodeGraphMode::for_step(cfg, offset, table_blocks, block_size);
            let words = decode_graph_step_words(cfg, offset);
            assert_eq!(words.len(), 6);
            let visible_g = (offset + 1) / 4;
            let tail_start = visible_g * 4;
            let tail_len = (offset + 1) - tail_start;
            assert_eq!(words[0], visible_g as u32);
            assert_eq!(words[1], tail_start as u32);
            assert_eq!(words[2], tail_len as u32);
            assert_eq!(
                &words[3..6],
                &[
                    (offset - 3) as u32,
                    (offset - 2) as u32,
                    (offset - 1) as u32
                ]
            );
            assert_eq!(mode.closes_group(), (offset + 1) % 4 == 0);
            if offset + 1 <= 2051 {
                assert_eq!(
                    mode,
                    DecodeGraphMode::Dense {
                        closes_group: (offset + 1) % 4 == 0
                    }
                );
                assert_eq!(mode.sparse_out_width(cfg), None);
                assert_eq!(mode.cap_groups(), None);
            } else {
                let phase = (offset + 1) % 4;
                assert_eq!(
                    mode,
                    DecodeGraphMode::Sparse {
                        phase,
                        cap_groups: 576
                    }
                );
                assert_eq!(mode.sparse_out_width(cfg), Some(2048 + phase));
                assert_eq!(mode.cap_groups(), Some(576));
            }
        }
        let ends = decode_graph_group_ends(cfg, 576);
        assert_eq!(ends.len(), 576);
        assert_eq!(ends[0], 3);
        assert_eq!(ends[512], 2051);
        assert_eq!(ends[575], 2303);
        Ok(())
    }

    #[test]
    fn scores_prefill_gemm_matches_reference() -> Result<()> {
        // Exercises the prefill GEMM path (`rows > 16 && rows * G >= 65_536`) against the f64
        // reference in both F32 and BF16 across CPU and active GPU backends.
        let rows = 64usize;
        let heads = 4usize;
        let dim = 128usize;
        let groups = 1024usize;
        let mut rng = StdRng::seed_from_u64(0x95a_beef);
        let q_data: Vec<f32> = (0..rows * heads * dim)
            .map(|_| rng.random_range(-0.5f32..0.5f32))
            .collect();
        let kc_data: Vec<f32> = (0..groups * dim)
            .map(|_| rng.random_range(-0.5f32..0.5f32))
            .collect();

        let devices = {
            let mut devs = vec![Device::Cpu];
            #[cfg(feature = "metal")]
            if let Ok(d) = Device::new_metal(0) {
                devs.push(d);
            }
            #[cfg(feature = "cuda")]
            if let Ok(d) = Device::new_cuda(0) {
                devs.push(d);
            }
            devs
        };

        let inv_sqrt = 1.0f64 / (dim as f64).sqrt();
        for dev in devices {
            for dtype in [DType::F32, DType::BF16] {
                let q =
                    Tensor::from_vec(q_data.clone(), (rows, heads, dim), &dev)?.to_dtype(dtype)?;
                let kc = Tensor::from_vec(kc_data.clone(), (groups, dim), &dev)?.to_dtype(dtype)?;
                let q_exact = q
                    .to_dtype(DType::F32)?
                    .to_device(&Device::Cpu)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                let kc_exact = kc
                    .to_dtype(DType::F32)?
                    .to_device(&Device::Cpu)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;

                let got = scores(&q, &kc)?.to_device(&Device::Cpu)?.to_vec2::<f32>()?;
                assert_eq!(got.len(), rows);
                assert_eq!(got[0].len(), groups);

                let mut max_diff = 0.0f64;
                for r in [0usize, 1, 31, rows - 1] {
                    for g in [0usize, 7, 511, groups - 1] {
                        let mut acc = 0.0f64;
                        for h in 0..heads {
                            let qb = (r * heads + h) * dim;
                            let kb = g * dim;
                            let mut dot = 0.0f64;
                            for d in 0..dim {
                                dot += f64::from(q_exact[qb + d]) * f64::from(kc_exact[kb + d]);
                            }
                            if dot > 0.0 {
                                acc += dot;
                            }
                        }
                        let want = acc * inv_sqrt;
                        max_diff = max_diff.max((f64::from(got[r][g]) - want).abs());
                    }
                }
                assert!(
                    max_diff < 1e-4,
                    "scores prefill GEMM {dtype:?} on {dev:?} max_diff={max_diff:.3e}"
                );
            }
        }
        Ok(())
    }

    /// Track 2 — QSA boundary coverage (`W = 512 * 4 + 4 - 1 = 2051`) on CUDA:
    /// Exercises 512, 2048, 2051, 2052 (first sparse token), 2048@offset=4096 (incremental
    /// sparse prefill), 4617, 10537, and 32768, verifying exact dense/sparse token counts,
    /// zero GPU->CPU syncs on the fused CUDA path, numerical parity, and elapsed latency.
    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_qsa_boundary_sweep_512_to_32768_zero_sync_and_parity() -> Result<()> {
        let Ok(dev) = Device::new_cuda(0) else {
            eprintln!("skipping cuda_qsa_boundary_sweep: no CUDA device");
            return Ok(());
        };
        // Production Zen 7 QSA geometry: heads=16, kv_heads=2, head_dim=256; indexer heads=4, dim=128, ratio=4, top_k=2048 -> W=2051.
        let cfg = Config::new(4, 128, 4, 2048)?;
        assert_eq!(cfg.width(), 2051);
        let heads = 16usize;
        let kv_heads = 2usize;
        let head_dim = 256usize;
        let max_ctx = 32768usize;
        let max_groups = max_ctx / cfg.ratio;

        // Allocate one shared deterministic BF16 K/V/kc buffer up to 32768 tokens (~192 MiB total).
        let k_all = Tensor::randn(0.0f32, 0.25, (1, kv_heads, max_ctx, head_dim), &dev)?
            .to_dtype(DType::BF16)?;
        let v_all = Tensor::randn(0.0f32, 0.25, (1, kv_heads, max_ctx, head_dim), &dev)?
            .to_dtype(DType::BF16)?;
        let kc_all =
            Tensor::randn(0.0f32, 0.25, (max_groups, cfg.dim), &dev)?.to_dtype(DType::BF16)?;

        let cases: &[(&str, usize, usize, bool)] = &[
            ("512_short_dense", 0, 512, true),
            ("2048_dense", 0, 2048, true),
            ("2051_exact_boundary", 0, 2051, true),
            ("2052_first_sparse", 0, 2052, true),
            ("2048_at_offset_4096", 4096, 2048, true),
            ("4617_sparse_prefill", 0, 4617, true),
            ("10537_long_parity", 0, 10537, true),
            ("32768_sustained_sparse", 0, 32768, false),
        ];

        for &(label, a, n, check_parity) in cases {
            let total_len = a + n;
            let k_slice = k_all.narrow(2, 0, total_len)?.contiguous()?;
            let v_slice = v_all.narrow(2, 0, total_len)?.contiguous()?;
            let kc = kc_all.narrow(0, 0, total_len / cfg.ratio)?.contiguous()?;
            let q_seq =
                Tensor::randn(0.0f32, 0.25, (heads, n, head_dim), &dev)?.to_dtype(DType::BF16)?;
            let iq = Tensor::randn(0.0f32, 0.25, (n, cfg.heads, cfg.dim), &dev)?
                .to_dtype(DType::BF16)?;
            let main = Pair::Eager(k_slice.clone(), v_slice.clone());

            let dense_expected = if a < cfg.width() {
                (cfg.width() - a).min(n)
            } else {
                0
            };
            let sparse_expected = n - dense_expected;

            let run_fused = || -> Result<Tensor> {
                if dense_expected == n {
                    Ok(try_dense_prefix_gpu(
                        &q_seq,
                        &main,
                        a,
                        dense_expected,
                        heads,
                        kv_heads,
                        head_dim,
                    )?
                    .expect("CUDA dense prefix"))
                } else if dense_expected > 0 {
                    let y_dense = try_dense_prefix_gpu(
                        &q_seq,
                        &main,
                        a,
                        dense_expected,
                        heads,
                        kv_heads,
                        head_dim,
                    )?
                    .expect("CUDA dense prefix");
                    let y_sparse = try_sparse_prefill_cuda(
                        &q_seq.narrow(1, dense_expected, sparse_expected)?,
                        &iq.narrow(0, dense_expected, sparse_expected)?,
                        &kc,
                        &main,
                        a + dense_expected,
                        &cfg,
                    )?
                    .expect("CUDA fused sparse prefill");
                    Tensor::cat(&[&y_dense, &y_sparse], 1)
                } else {
                    Ok(try_sparse_prefill_cuda(&q_seq, &iq, &kc, &main, a, &cfg)?
                        .expect("CUDA fused sparse prefill"))
                }
            };

            // Warmup once
            let _ = run_fused()?;
            dev.synchronize()?;

            let before = crate::models::zen7_telemetry::snapshot();
            let t0 = std::time::Instant::now();
            let y_fast = run_fused()?;
            dev.synchronize()?;
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
            let diff_c = crate::models::zen7_telemetry::snapshot().delta_since(&before);

            assert_eq!(
                diff_c.qsa_gpu_to_cpu_syncs, 0,
                "{label}: fused CUDA QSA path must have 0 GPU->CPU syncs, got {}",
                diff_c.qsa_gpu_to_cpu_syncs
            );
            assert_eq!(
                diff_c.qsa_dense_prefix_tokens, dense_expected as u64,
                "{label}: dense token mismatch"
            );
            assert_eq!(
                diff_c.qsa_sparse_prefill_tokens, sparse_expected as u64,
                "{label}: sparse token mismatch"
            );
            if sparse_expected > 0 {
                assert_eq!(
                    diff_c.qsa_sparse_prefill_cuda_calls, 1,
                    "{label}: expected 1 fused CUDA sparse prefill dispatch"
                );
            } else {
                assert_eq!(
                    diff_c.qsa_sparse_prefill_cuda_calls, 0,
                    "{label}: dense-only geometry should not dispatch sparse kernel"
                );
            }

            let mut max_diff = f32::NAN;
            if check_parity && sparse_expected > 0 {
                // Verify tail slice (up to 64 sparse positions) against reference select()+sparse().
                let sample_n = sparse_expected.min(64);
                let tail_off = n - sample_n;
                let pos: Vec<usize> = (a + tail_off..a + n).collect();
                let sel = select(&iq.narrow(0, tail_off, sample_n)?, &kc, &pos, &cfg)?;
                let y_ref_tail =
                    sparse(&q_seq.narrow(1, tail_off, sample_n)?, &sel, &main, kv_heads)?;
                let y_fast_tail = y_fast.narrow(1, tail_off, sample_n)?;
                max_diff = (&y_ref_tail.to_dtype(DType::F32)?
                    - &y_fast_tail.to_dtype(DType::F32)?)?
                    .abs()?
                    .max_all()?
                    .to_scalar::<f32>()?;
                assert!(
                    max_diff < 2e-2,
                    "{label}: CUDA fused QSA sparse parity diff={max_diff}"
                );
            }

            eprintln!(
                "[Track2 QSA CUDA {label}] offset={a} n={n} dense={dense_expected} sparse={sparse_expected} cuda_sparse_calls={} gpu_cpu_syncs={} elapsed_ms={elapsed_ms:.2} (10L={:.1}ms) max_diff={max_diff:.5}",
                diff_c.qsa_sparse_prefill_cuda_calls,
                diff_c.qsa_gpu_to_cpu_syncs,
                elapsed_ms * 10.0,
            );
        }
        Ok(())
    }

    #[test]
    fn qsa_zen7_24k_paged_fp8_and_bf16_prefill_decode_parity() -> Result<()> {
        // Zen 7 exact native QSA geometry at 24K (`kv_len = 24_576`, 6,144 groups, 1,536 blocks)
        // with PagedAttention Standard 5D-K / 4D-V in BOTH BF16 and F8E4M3 (non-unit scales).
        let dev = {
            #[cfg(feature = "metal")]
            {
                Device::new_metal(0).unwrap_or(Device::Cpu)
            }
            #[cfg(not(feature = "metal"))]
            {
                Device::Cpu
            }
        };
        let cfg = Config::new(4, 128, 4, 2048)?;
        let heads = 16usize;
        let kv_heads = 2usize;
        let head_dim = 256usize;
        let block_size = 16usize;
        let total = 24_576usize;
        let n_prefill = 16usize;
        let a_prefill = total - n_prefill;
        let groups = total / cfg.ratio; // 6,144
        let num_blocks = total / block_size; // 1,536

        // Deterministic long-context distribution: 64 leading sink tokens + 3 distant salient
        // clusters (3K, 9K, 15K) + local tail [23552..24576), where the learned QSA indexer keys
        // `kc` assign high scores to sinks, salient clusters, and recent groups.
        let mut rng = StdRng::seed_from_u64(0x7E27_24A7_CAFE);
        let mut k_f32 = vec![0.0f32; kv_heads * total * head_dim];
        let mut v_f32 = vec![0.0f32; kv_heads * total * head_dim];
        let mut q_sig = vec![0.0f32; head_dim];
        for (d, slot) in q_sig.iter_mut().enumerate() {
            *slot = if d % 2 == 0 { 0.85 } else { -0.85 };
        }
        let salient_tok = |t: usize| {
            t < 64
                || (3072..3088).contains(&t)
                || (9216..9232).contains(&t)
                || (15360..15376).contains(&t)
                || t >= total - 512
        };
        for h in 0..kv_heads {
            for t in 0..total {
                let base = (h * total + t) * head_dim;
                let is_salient = salient_tok(t);
                for d in 0..head_dim {
                    let noise = rng.random_range(-0.12f32..0.12f32);
                    k_f32[base + d] = if is_salient {
                        q_sig[d] * 1.10 + noise * 0.2
                    } else {
                        -q_sig[d] * 0.15 + noise
                    };
                    v_f32[base + d] = if is_salient { 0.75 + noise } else { noise };
                }
            }
        }
        let mut q_f32 = vec![0.0f32; heads * n_prefill * head_dim];
        for h in 0..heads {
            for qi in 0..n_prefill {
                let base = (h * n_prefill + qi) * head_dim;
                for d in 0..head_dim {
                    q_f32[base + d] = q_sig[d] * 1.05 + rng.random_range(-0.05f32..0.05f32);
                }
            }
        }
        let mut iq_f32 = vec![0.0f32; n_prefill * cfg.heads * cfg.dim];
        for v in &mut iq_f32 {
            *v = 0.5;
        }
        let mut kc_f32 = vec![0.0f32; groups * cfg.dim];
        for g in 0..groups {
            let t0 = g * cfg.ratio;
            let sal = (0..cfg.ratio).any(|r| salient_tok(t0 + r));
            let val = if sal { 1.0f32 } else { 0.05f32 };
            for d in 0..cfg.dim {
                kc_f32[g * cfg.dim + d] = val + rng.random_range(-0.01f32..0.01f32);
            }
        }

        // Exact full 24K dense causal attention reference (F32) on `q_f32` at positions `a_prefill..total`.
        let dense_ref = {
            let q_t = Tensor::from_vec(q_f32.clone(), (1, heads, n_prefill, head_dim), &dev)?;
            let k_t = Tensor::from_vec(k_f32.clone(), (1, kv_heads, total, head_dim), &dev)?;
            let v_t = Tensor::from_vec(v_f32.clone(), (1, kv_heads, total, head_dim), &dev)?;
            attend(&q_t, &k_t, &v_t)?
                .squeeze(0)?
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?
        };
        let dense_decode_ref: Vec<f32> = (0..heads)
            .flat_map(|h| {
                let start = (h * n_prefill + (n_prefill - 1)) * head_dim;
                dense_ref[start..start + head_dim].iter().copied()
            })
            .collect();

        // Shuffled physical block table covering all 1,536 blocks.
        let table: Vec<u32> = (0..num_blocks)
            .map(|i| ((i * 13 + 7) % num_blocks) as u32)
            .collect();
        let table_gpu = Tensor::from_slice(&table, table.len(), &dev)?;

        let metrics = |a: &[f32], b: &[f32]| -> (f64, f64, f64) {
            let (mut dot, mut na, mut nb, mut max_d, mut sum_d) = (0.0, 0.0, 0.0, 0.0f64, 0.0);
            for (&x, &y) in a.iter().zip(b.iter()) {
                let (xf, yf) = (f64::from(x), f64::from(y));
                dot += xf * yf;
                na += xf * xf;
                nb += yf * yf;
                let d = (xf - yf).abs();
                max_d = max_d.max(d);
                sum_d += d;
            }
            (
                dot / (na.sqrt() * nb.sqrt()).max(1e-12),
                max_d,
                sum_d / a.len() as f64,
            )
        };

        let q_dt = if dev.is_metal() {
            DType::BF16
        } else {
            DType::F32
        };
        for &(label, kv_dt, k_scale_v, v_scale_v, min_cos) in &[
            ("paged_bf16", q_dt, 1.0f32, 1.0f32, 0.9999f64),
            ("paged_fp8", DType::F8E4M3, 0.75f32, 1.25f32, 0.9995f64),
        ] {
            let x_vec = if kv_dt == DType::F8E4M3 {
                16usize
            } else if kv_dt == DType::F32 {
                4usize
            } else {
                8usize
            };
            let chunks = head_dim / x_vec;
            let mut kb = vec![0.0f32; num_blocks * kv_heads * chunks * block_size * x_vec];
            let mut vb = vec![0.0f32; num_blocks * kv_heads * head_dim * block_size];
            let inv_ks = if kv_dt == DType::F8E4M3 {
                1.0 / k_scale_v
            } else {
                1.0
            };
            let inv_vs = if kv_dt == DType::F8E4M3 {
                1.0 / v_scale_v
            } else {
                1.0
            };
            for h in 0..kv_heads {
                for tok in 0..total {
                    let blk = table[tok / block_size] as usize;
                    let off = tok % block_size;
                    let src = (h * total + tok) * head_dim;
                    for d in 0..head_dim {
                        let k_idx = (((blk * kv_heads + h) * chunks + d / x_vec) * block_size
                            + off)
                            * x_vec
                            + (d % x_vec);
                        let v_idx = ((blk * kv_heads + h) * head_dim + d) * block_size + off;
                        kb[k_idx] = k_f32[src + d] * inv_ks;
                        vb[v_idx] = v_f32[src + d] * inv_vs;
                    }
                }
            }
            let k_p = Tensor::from_vec(
                kb,
                (num_blocks, kv_heads, chunks, block_size, x_vec),
                &Device::Cpu,
            )?
            .to_dtype(kv_dt)?
            .to_device(&dev)?;
            let v_p = Tensor::from_vec(
                vb,
                (num_blocks, kv_heads, head_dim, block_size),
                &Device::Cpu,
            )?
            .to_dtype(kv_dt)?
            .to_device(&dev)?;
            let k_scale = (kv_dt == DType::F8E4M3)
                .then(|| Tensor::from_vec(vec![k_scale_v], (1,), &dev))
                .transpose()?;
            let v_scale = (kv_dt == DType::F8E4M3)
                .then(|| Tensor::from_vec(vec![v_scale_v], (1,), &dev))
                .transpose()?;

            let kv_pair = (k_p, v_p);
            let main = Pair::paged_with_scales(
                &kv_pair,
                (k_scale.as_ref(), v_scale.as_ref()),
                Some(q_dt),
                &table,
                Some(&table_gpu),
                block_size,
            )?;
            let q_seq = Tensor::from_vec(q_f32.clone(), (heads, n_prefill, head_dim), &dev)?
                .to_dtype(q_dt)?;
            let iq = Tensor::from_vec(iq_f32.clone(), (n_prefill, cfg.heads, cfg.dim), &dev)?
                .to_dtype(q_dt)?;
            let kc = Tensor::from_vec(kc_f32.clone(), (groups, cfg.dim), &dev)?.to_dtype(q_dt)?;

            // 1. 24K QSA sparse prefill (`try_sparse_prefill_gpu` on GPU, `select + sparse` fallback on CPU)
            let y_prefill = match try_sparse_prefill_gpu(&q_seq, &iq, &kc, &main, a_prefill, &cfg)?
            {
                Some(y) => y,
                None => {
                    let pos: Vec<usize> = (a_prefill..total).collect();
                    let sel = select(&iq, &kc, &pos, &cfg)?;
                    sparse(&q_seq, &sel, &main, kv_heads)?
                }
            }
            .to_dtype(DType::F32)?
            .to_device(&Device::Cpu)?
            .flatten_all()?
            .to_vec1::<f32>()?;

            // 2. 24K QSA single-token sparse decode at `pos = total - 1 = 24_575`
            let q_dec = q_seq.narrow(1, n_prefill - 1, 1)?;
            let iq_dec = iq.narrow(0, n_prefill - 1, 1)?;
            let pos_dec = total - 1;
            let visible_g = cfg.visible(pos_dec).min(groups);
            assert!(
                visible_g > cfg.blocks,
                "24K decode must enter sparse QSA path"
            );
            let y_decode = if !dev.is_cpu() {
                let tail_start = visible_g * cfg.ratio;
                let tail_len = (pos_dec + 1).saturating_sub(tail_start);
                let out_width = cfg.blocks * cfg.ratio + tail_len;
                let s_gpu = scores(&iq_dec, &kc.narrow(0, 0, visible_g)?)?;
                let meta_t = Tensor::from_vec(
                    vec![visible_g as u32, tail_start as u32, tail_len as u32],
                    (3,),
                    &dev,
                )?;
                let tokens_gpu = hanzo_ml::dflash2_qsa::try_qsa_topk_expand(
                    &s_gpu, &meta_t, cfg.blocks, cfg.ratio, out_width,
                )?
                .expect("try_qsa_topk_expand must dispatch on GPU at 24K");
                let tokens_1d = tokens_gpu.squeeze(0)?;
                let k_sel = main
                    .try_rows_by_tokens(&tokens_1d, true)?
                    .expect("paged K gather must dispatch on GPU at 24K");
                let v_sel = main
                    .try_rows_by_tokens(&tokens_1d, false)?
                    .expect("paged V gather must dispatch on GPU at 24K");
                attend_single_sparse(&q_dec, &k_sel, &v_sel, heads, kv_heads, head_dim)?
            } else {
                let sel = select(&iq_dec, &kc, &[pos_dec], &cfg)?;
                sparse(&q_dec, &sel, &main, kv_heads)?
            }
            .to_dtype(DType::F32)?
            .to_device(&Device::Cpu)?
            .flatten_all()?
            .to_vec1::<f32>()?;

            let (p_cos, p_max, p_mean) = metrics(&y_prefill, &dense_ref);
            let (d_cos, d_max, d_mean) = metrics(&y_decode, &dense_decode_ref);
            eprintln!(
                "QSA_24K_PARITY label={label} device={dev:?} kv_len={total} \
                 prefill_cos={p_cos:.6} prefill_max_diff={p_max:.6} prefill_mean_diff={p_mean:.6} \
                 decode_cos={d_cos:.6} decode_max_diff={d_max:.6} decode_mean_diff={d_mean:.6}"
            );
            assert!(
                p_cos >= min_cos,
                "QSA 24K {label} prefill cosine {p_cos:.6} < {min_cos} (max_diff={p_max:.6})"
            );
            assert!(
                d_cos >= min_cos,
                "QSA 24K {label} decode cosine {d_cos:.6} < {min_cos} (max_diff={d_max:.6})"
            );
        }
        Ok(())
    }

    /// Helper: build a real `(GatedFullAttention, Indexer, Qwen3VLRotaryEmbedding)` with custom
    /// `max_seq_len`, `qsa_cfg`, and optional deterministic orthogonal projections for needle/sink
    /// experiments.
    fn build_sliding_layer(
        dir: &std::path::Path,
        max_seq_len: usize,
        qsa_cfg: Config,
        structured_weights: bool,
    ) -> Result<(GatedFullAttention, Indexer, Qwen3VLRotaryEmbedding)> {
        use crate::models::quantized_qwen3_5_moe::PropsGGUF;
        let heads = 4usize;
        let kv_heads = 2usize;
        let hd = 16usize;
        let hidden = HIDDEN;
        let rot_dim = ROT; // 8 of 16 rotated -> 8 unrotated semantic channels (matches Zen 7 partial RoPE)
        let mut rng = StdRng::seed_from_u64(0x7173_7377);
        let mut tensors = Vec::new();

        let make_mat = |rows: usize, cols: usize, rng: &mut StdRng, ident: bool| -> Vec<f32> {
            if ident {
                let mut m = vec![0.0f32; rows * cols];
                for r in 0..rows {
                    let c = r % cols;
                    m[r * cols + c] = 1.0;
                }
                m
            } else {
                (0..rows * cols)
                    .map(|_| rng.random_range(-0.35f32..0.35))
                    .collect()
            }
        };

        // Main attention weights: if `structured_weights`, make q/k/v map hidden channels directly
        // into head channels (with gate = +2.0 so sigmoid(gate) ~ 0.88) so needle/sink subspaces
        // are cleanly separable without artificial weight hacks.
        let mut q_data = make_mat(2 * heads * hd, hidden, &mut rng, false);
        let mut k_data = make_mat(kv_heads * hd, hidden, &mut rng, false);
        let mut v_data = make_mat(kv_heads * hd, hidden, &mut rng, false);
        let mut o_data = make_mat(hidden, heads * hd, &mut rng, false);
        let mut iq_data = make_mat(qsa_cfg.heads * qsa_cfg.dim, hidden, &mut rng, false);
        let mut ik_data = make_mat(qsa_cfg.dim, hidden, &mut rng, false);
        let qn_data = if structured_weights {
            vec![2.0f32; hd]
        } else {
            folded(&mut rng, hd)
        };
        let kn_data = if structured_weights {
            vec![1.0f32; hd]
        } else {
            folded(&mut rng, hd)
        };
        let iqn_data = if structured_weights {
            vec![1.0f32; qsa_cfg.dim]
        } else {
            folded(&mut rng, qsa_cfg.dim)
        };
        let ikn_data = if structured_weights {
            vec![1.0f32; qsa_cfg.dim]
        } else {
            folded(&mut rng, qsa_cfg.dim)
        };

        if structured_weights {
            q_data.fill(0.0);
            k_data.fill(0.0);
            v_data.fill(0.0);
            o_data.fill(0.0);
            iq_data.fill(0.0);
            ik_data.fill(0.0);
            // Map hidden[0..hd] -> each head's Q, K, V, and gate channel 0 -> +1.0.
            for h in 0..heads {
                for d in 0..hd {
                    let q_row = h * (2 * hd) + d;
                    q_data[q_row * hidden + (d % hidden)] = 1.0;
                    let gate_row = h * (2 * hd) + hd + d;
                    q_data[gate_row * hidden + (d % hidden)] = 0.5;
                }
            }
            for h in 0..kv_heads {
                for d in 0..hd {
                    k_data[(h * hd + d) * hidden + (d % hidden)] = 1.0;
                    v_data[(h * hd + d) * hidden + (d % hidden)] = 1.0;
                }
            }
            for out_i in 0..hidden {
                let col = out_i % (heads * hd);
                o_data[out_i * (heads * hd) + col] = 1.0;
            }
            for h in 0..qsa_cfg.heads {
                for d in 0..qsa_cfg.dim {
                    iq_data[(h * qsa_cfg.dim + d) * hidden + (d % hidden)] = 1.0;
                }
            }
            for d in 0..qsa_cfg.dim {
                ik_data[d * hidden + (d % hidden)] = 1.0;
            }
        }

        let dev = Device::Cpu;
        let qtz = |data: Vec<f32>, shape: &[usize]| -> Result<QTensor> {
            QTensor::quantize(&Tensor::from_vec(data, shape, &dev)?, GgmlDType::F32)
        };
        tensors.push(("blk.3.attn_q.weight", qtz(q_data, &[2 * heads * hd, hidden])?));
        tensors.push(("blk.3.attn_k.weight", qtz(k_data, &[kv_heads * hd, hidden])?));
        tensors.push(("blk.3.attn_v.weight", qtz(v_data, &[kv_heads * hd, hidden])?));
        tensors.push(("blk.3.attn_output.weight", qtz(o_data, &[hidden, heads * hd])?));
        tensors.push(("blk.3.attn_q_norm.weight", qtz(qn_data, &[hd])?));
        tensors.push(("blk.3.attn_k_norm.weight", qtz(kn_data, &[hd])?));
        tensors.push((
            "blk.3.indexer.q_proj.weight",
            qtz(iq_data, &[qsa_cfg.heads * qsa_cfg.dim, hidden])?,
        ));
        tensors.push((
            "blk.3.indexer.k_proj.weight",
            qtz(ik_data, &[qsa_cfg.dim, hidden])?,
        ));
        tensors.push(("blk.3.indexer.q_norm.weight", qtz(iqn_data, &[qsa_cfg.dim])?));
        tensors.push(("blk.3.indexer.k_norm.weight", qtz(ikn_data, &[qsa_cfg.dim])?));

        let u32v = |v: usize| gguf_file::Value::U32(v as u32);
        let ratios = gguf_file::Value::Array(
            [0, 0, 0, qsa_cfg.ratio as i32]
                .map(gguf_file::Value::I32)
                .to_vec(),
        );
        let arch = gguf_file::Value::String("zen6".to_string());
        let (ih, id, itk) = (
            u32v(qsa_cfg.heads),
            u32v(qsa_cfg.dim),
            u32v(qsa_cfg.blocks * qsa_cfg.ratio),
        );
        let metadata = [
            ("general.architecture", &arch),
            ("zen6.attention.indexer.head_count", &ih),
            ("zen6.attention.indexer.key_length", &id),
            ("zen6.attention.indexer.top_k", &itk),
            ("zen6.attention.compress_ratios", &ratios),
        ];
        let path = dir.join(format!("sliding_{structured_weights}_{max_seq_len}.gguf"));
        let mut file = std::fs::File::create(&path).map_err(hanzo_ml::Error::msg)?;
        let tensor_refs: Vec<(&str, &QTensor)> = tensors.iter().map(|(n, t)| (*n, t)).collect();
        gguf_file::write(&mut file, &metadata, &tensor_refs)?;

        let mut files = [std::fs::File::open(&path).map_err(hanzo_ml::Error::msg)?];
        let mut readers: Vec<&mut std::fs::File> = files.iter_mut().collect();
        let mut ct = Content::from_readers(&mut readers)?;
        let props = PropsGGUF {
            head_count: heads,
            head_count_kv: kv_heads,
            block_count: 4,
            embedding_length: hidden,
            rms_norm_eps: EPS,
            max_seq_len,
            rope_freq_base: THETA,
            head_dim: hd,
            rot_dim,
            mrope_section: vec![2, 1, 1],
            full_attention_interval: 4,
            conv_kernel: 4,
            head_k_dim: 4,
            head_v_dim: 4,
            num_k_heads: 1,
            num_v_heads: 1,
            num_experts: None,
            num_experts_per_tok: 0,
            moe_intermediate_size: 0,
            is_moe: false,
            nextn_predict_layers: 0,
        };
        let rotary = Qwen3VLRotaryEmbedding::new(THETA, rot_dim, &dev, vec![2, 1, 1])?;
        let attn = GatedFullAttention::load(
            &mut ct,
            "blk.3",
            &props,
            Arc::new(rotary.clone()),
            None,
            &dev,
            DType::F32,
        )?
        .qsa();
        let indexer = Indexer::from_gguf(&mut ct, "blk.3", qsa_cfg, EPS, &dev)?;
        Ok((attn, indexer, rotary))
    }

    /// Requirement 2: Exact Attention Invariance Under Eviction.
    /// When distant tokens have zero weight (evicted cleanly with `S = 0, L = 0`), attention
    /// output after evicting `delta = 16` tokens and applying `rerotate_partial_rope_neg_delta`
    /// matches a fresh un-evicted window to `< 1e-4` (both in dense and sparse QSA regimes).
    #[test]
    fn unlimited_qsa_attention_invariance_under_eviction() -> Result<()> {
        use crate::kv_cache::{QsaSlidingLayerState, QsaSlidingWindowConfig};
        let dir = tempfile::tempdir().map_err(hanzo_ml::Error::msg)?;
        // blocks = 8, ratio = 4 -> width = 35, so 32 tokens run dense and exact.
        let qsa_cfg = Config::new(2, 16, 4, 32)?;
        let (attn, indexer, _rotary) = build_sliding_layer(dir.path(), 256, qsa_cfg, false)?;
        let dev = Device::Cpu;
        let mut rng = StdRng::seed_from_u64(0x7173_a002);

        let delta = 16usize;
        let kept = 16usize;
        let q_len = 16usize;
        let total = delta + kept + q_len; // 48 tokens
        let u_data: Vec<f32> = (0..total * HIDDEN)
            .map(|_| rng.random_range(-0.8f32..0.8))
            .collect();
        let u_all = Tensor::from_vec(u_data, (1, total, HIDDEN), &dev)?;

        // Run A (evicted): cap = 32 (S=0, L=0, W=32).
        // Step 1: ingest [0..32) (prefix delta=16 + kept=16) -> cache full at 32.
        // Step 2: ingest [32..48) (q_len=16) -> evicts oldest delta=16 tokens, applies R(-16)
        // to kept K & kc at [16..32) -> [0..16), then appends [32..48) at logical [16..32)!
        let sw_cfg = QsaSlidingWindowConfig::zen7()
            .with_sink_tokens(0)
            .with_landmark_tokens(0)
            .with_window_tokens(32);
        let mut state_a = QsaSlidingLayerState::new(sw_cfg, qsa_cfg.ratio)?;
        let (mut kv_a, mut idx_a) = state_a.new_bounded_caches();
        let _ = forward_sliding(
            &attn,
            &indexer,
            &u_all.narrow(1, 0, delta + kept)?,
            &mut kv_a,
            &mut idx_a,
            &mut state_a,
        )?;
        assert_eq!(kv_a.current_seq_len(), 32);
        let y_evicted = forward_sliding(
            &attn,
            &indexer,
            &u_all.narrow(1, delta + kept, q_len)?,
            &mut kv_a,
            &mut idx_a,
            &mut state_a,
        )?;
        assert_eq!(state_a.evictions, 1);
        assert_eq!(state_a.evicted_tokens, delta as u64);
        assert_eq!(kv_a.current_seq_len(), 32);

        // Run B (fresh un-evicted window): start empty, ingest ONLY [16..32) then [32..48).
        let mut state_b = QsaSlidingLayerState::new(sw_cfg, qsa_cfg.ratio)?;
        let (mut kv_b, mut idx_b) = state_b.new_bounded_caches();
        let _ = forward_sliding(
            &attn,
            &indexer,
            &u_all.narrow(1, delta, kept)?,
            &mut kv_b,
            &mut idx_b,
            &mut state_b,
        )?;
        let y_fresh = forward_sliding(
            &attn,
            &indexer,
            &u_all.narrow(1, delta + kept, q_len)?,
            &mut kv_b,
            &mut idx_b,
            &mut state_b,
        )?;
        assert_eq!(state_b.evictions, 0);

        let got = f64s(&y_evicted)?;
        let want = f64s(&y_fresh)?;
        let max_err = got
            .iter()
            .zip(want.iter())
            .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
        println!(
            "[Attention Invariance] delta={delta} kept={kept} q_len={q_len}: max_abs_err={max_err:.3e}"
        );
        assert!(
            max_err < 1e-4,
            "Attention invariance under eviction failed: max_abs_err={max_err:.3e} >= 1e-4"
        );
        Ok(())
    }

    /// Requirement 3a: Unlimited Streaming Proof (`16x` past `max_position_embeddings = 256` AND
    /// `global_pos = 10_000_000`) with strictly O(1) bounded KV & QSA index cache memory.
    #[test]
    fn unlimited_qsa_streaming_16x_past_max_seq_len_and_10m_pos() -> Result<()> {
        use crate::kv_cache::{QsaSlidingLayerState, QsaSlidingWindowConfig};
        let dir = tempfile::tempdir().map_err(hanzo_ml::Error::msg)?;
        // blocks = 8, ratio = 4 -> width = 35 < cap = 112 so sparse QSA runs continuously!
        let qsa_cfg = Config::new(2, 16, 4, 32)?;
        let (attn, indexer, _rotary) = build_sliding_layer(dir.path(), 256, qsa_cfg, false)?;
        let dev = Device::Cpu;
        let mut rng = StdRng::seed_from_u64(0x7173_a003);

        let sw_cfg = QsaSlidingWindowConfig::zen7()
            .with_sink_tokens(16)
            .with_landmark_tokens(32)
            .with_window_tokens(64);
        let mut state = QsaSlidingLayerState::new(sw_cfg, qsa_cfg.ratio)?;
        assert_eq!(state.zones.capacity, 112);
        let (mut kv, mut idx) = state.new_bounded_caches();

        // Stream T = 4,096 tokens (16x past max_seq_len = 256) with checkpoints at 112, 512, 2048, 4096.
        let checkpoints = [112usize, 512, 2048, 4096];
        let mut streamed = 0usize;
        for &target in &checkpoints {
            let chunk_total = target - streamed;
            let data: Vec<f32> = (0..chunk_total * HIDDEN)
                .map(|_| rng.random_range(-0.6f32..0.6))
                .collect();
            let u_chunk = Tensor::from_vec(data, (1, chunk_total, HIDDEN), &dev)?;
            // Mix prefill-style chunks and single-token decode steps (last 8 tokens of each checkpoint).
            let bulk = chunk_total.saturating_sub(8);
            if bulk > 0 {
                let y = forward_sliding(
                    &attn,
                    &indexer,
                    &u_chunk.narrow(1, 0, bulk)?,
                    &mut kv,
                    &mut idx,
                    &mut state,
                )?;
                let vals = y.flatten_all()?.to_vec1::<f32>()?;
                assert!(vals.iter().all(|v| v.is_finite()), "NaN/Inf in bulk stream at T={target}");
            }
            for step in bulk..chunk_total {
                let y = forward_sliding(
                    &attn,
                    &indexer,
                    &u_chunk.narrow(1, step, 1)?,
                    &mut kv,
                    &mut idx,
                    &mut state,
                )?;
                let vals = y.flatten_all()?.to_vec1::<f32>()?;
                assert!(vals.iter().all(|v| v.is_finite()), "NaN/Inf in decode step at T={target}");
            }
            streamed = target;

            let kv_backing_cap = match &kv {
                KvCache::Normal { k, .. } => k.all_data.as_ref().unwrap().dim(2)?,
                _ => unreachable!(),
            };
            let idx_backing_cap = match &idx {
                KvCache::Normal { k, .. } => k.all_data.as_ref().unwrap().dim(2)?,
                _ => unreachable!(),
            };
            println!(
                "[Unlimited Streaming 16x] T={target:4}: kv_len={} (backing={kv_backing_cap}), \
                 idx_len={} (backing={idx_backing_cap}), evictions={}, landmark_promotions={}",
                kv.current_seq_len(),
                idx.current_seq_len(),
                state.evictions,
                state.landmark_promotions
            );
            assert_eq!(kv.current_seq_len(), 112);
            assert_eq!(idx.current_seq_len(), 112);
            assert_eq!(kv_backing_cap, 112);
            assert_eq!(idx_backing_cap, 112);
            assert_eq!(state.global_tokens_seen, target as u64);
        }

        // Advance global position counter to 10,000,000 and verify zero NaN/Inf/OOB!
        state.global_tokens_seen = 10_000_000;
        for step in 0..16 {
            let data: Vec<f32> = (0..HIDDEN).map(|_| rng.random_range(-0.6f32..0.6)).collect();
            let u1 = Tensor::from_vec(data, (1, 1, HIDDEN), &dev)?;
            let y = forward_sliding(&attn, &indexer, &u1, &mut kv, &mut idx, &mut state)?;
            let vals = y.flatten_all()?.to_vec1::<f32>()?;
            assert!(
                vals.iter().all(|v| v.is_finite()),
                "NaN/Inf at global_pos={}",
                10_000_000 + step
            );
            let kv_backing_cap = match &kv {
                KvCache::Normal { k, .. } => k.all_data.as_ref().unwrap().dim(2)?,
                _ => unreachable!(),
            };
            // Single-token decode evicts in whole QSA groups (`ratio = 4`), so `current_seq_len`
            // cycles cleanly in `[cap - ratio + 1 ..= cap] = [109..=112]` while backing memory
            // stays strictly fixed at `112`.
            assert!(kv.current_seq_len() <= 112 && kv.current_seq_len() >= 109);
            assert_eq!(idx.current_seq_len(), kv.current_seq_len());
            assert_eq!(kv_backing_cap, 112);
        }
        assert_eq!(kv.current_seq_len(), 112);
        assert_eq!(idx.current_seq_len(), 112);
        assert_eq!(state.global_tokens_seen, 10_000_016);
        println!(
            "[Unlimited Streaming 10M] global_pos={} kv_len={} idx_len={} finite=true",
            state.global_tokens_seen,
            kv.current_seq_len(),
            idx.current_seq_len()
        );
        Ok(())
    }

    /// Helper: compute exact softmax attention weights `[heads, kv_len]` of a single query `u_q`
    /// (`[1, 1, HIDDEN]`) at logical position `q_pos` against the current cached keys in `kv`.
    fn single_query_attn_weights(
        attn: &GatedFullAttention,
        u_q: &Tensor,
        q_pos: usize,
        kv: &KvCache,
    ) -> Result<Vec<Vec<f32>>> {
        let dev = u_q.device();
        let planes = Tensor::from_vec(vec![q_pos as u32; 3], (3, 1, 1), dev)?;
        let cos_sin = attn.rotary_cos_sin(&planes, u_q.dtype())?;
        let (q, _k, _v, _g) = attn.project(u_q, &cos_sin)?; // [1, heads, 1, hd]
        let k_cache = kv.k()?.expect("non-empty kv cache"); // [1, kv_heads, L, hd]
        let (heads, kv_heads, hd) = attn.heads();
        let group = heads / kv_heads;
        let q32 = q.squeeze(0)?.squeeze(1)?.to_dtype(DType::F32)?; // [heads, hd]
        let k32 = k_cache.squeeze(0)?.to_dtype(DType::F32)?; // [kv_heads, L, hd]
        let scale = 1.0f32 / (hd as f32).sqrt();
        let mut weights = Vec::with_capacity(heads);
        for h in 0..heads {
            let qh = q32.get(h)?; // [hd]
            let kh = k32.get(h / group)?; // [L, hd]
            let logits = (kh.matmul(&qh.unsqueeze(1)?)?.squeeze(1)? * f64::from(scale))?
                .to_vec1::<f32>()?;
            let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = logits.iter().map(|&v| (v - max_l).exp()).collect();
            let sum: f32 = exps.iter().sum();
            weights.push(exps.into_iter().map(|e| e / sum).collect());
        }
        Ok(weights)
    }

    /// Requirement 3b: QSA Landmark Needle Recall (pos 80 queried at pos 2,048) vs Naive Drop-Tail
    /// Sliding Window (`landmarks = 0`, identical `cap = 112`).
    #[test]
    fn unlimited_qsa_landmark_needle_recall_vs_naive_window() -> Result<()> {
        use crate::kv_cache::{QsaSlidingLayerState, QsaSlidingWindowConfig};
        let dir = tempfile::tempdir().map_err(hanzo_ml::Error::msg)?;
        // blocks = 8, ratio = 4 -> width = 35 < cap = 112 (true sparse QSA selection active!)
        let qsa_cfg = Config::new(2, 16, 4, 32)?;
        let (attn, indexer, _rotary) = build_sliding_layer(dir.path(), 256, qsa_cfg, true)?;
        let dev = Device::Cpu;

        // Hidden layout (HIDDEN = 24, head_dim = 16, rot_dim = 8):
        // Unrotated semantic channels are 8..16:
        // - Sink tokens [0..16): anchor signature on channel 8
        // - Filler tokens (all other positions): diverse zero-mean random background vectors on
        //   channels 0..10 (so consecutive filler tokens partially cancel under QSA group pooling
        //   and have low cross-token QSA score, as in real text)
        // - Needle group at global pos [80..84): coherent high-salience semantic signature on
        //   unrotated NoPE channels 10..16 (pools constructively in QSA `compress` and scores
        //   strongly under QSA indexer + attention even 2,000 tokens later!)
        let mut rng = StdRng::seed_from_u64(0x7173_a099);
        let mut stream_data = Vec::with_capacity(2048 * HIDDEN);
        for t in 0..2048usize {
            let mut v = vec![0.0f32; HIDDEN];
            if t < 16 {
                v[8] = 1.0;
            } else if (80..84).contains(&t) {
                for d in 10..16 {
                    v[d] = 3.0;
                }
            } else {
                // Diverse background tokens across channels 0..10 (low inter-token alignment).
                for d in 0..10 {
                    v[d] = rng.random_range(-1.0f32..1.0);
                }
            }
            stream_data.extend_from_slice(&v);
        }
        let u_stream = Tensor::from_vec(stream_data, (1, 2048, HIDDEN), &dev)?;
        let mut q_tok = vec![0.0f32; HIDDEN];
        for d in 10..16 {
            q_tok[d] = 3.0;
        }
        let u_query = Tensor::from_vec(q_tok, (1, 1, HIDDEN), &dev)?;

        // 1. Three-Zone QSA Landmarks: S=16, L=32, W=64 (cap=112).
        let cfg_lm = QsaSlidingWindowConfig::zen7()
            .with_sink_tokens(16)
            .with_landmark_tokens(32)
            .with_window_tokens(64);
        let mut st_lm = QsaSlidingLayerState::new(cfg_lm, qsa_cfg.ratio)?;
        let (mut kv_lm, mut idx_lm) = st_lm.new_bounded_caches();
        // Stream 2,048 tokens in 32-token chunks.
        for start in (0..2048).step_by(32) {
            let _ = forward_sliding(
                &attn,
                &indexer,
                &u_stream.narrow(1, start, 32)?,
                &mut kv_lm,
                &mut idx_lm,
                &mut st_lm,
            )?;
        }
        assert_eq!(kv_lm.current_seq_len(), 112);

        // Locate the promoted needle group (global_start == 80) in Zone 1 landmarks!
        let lm_starts = st_lm.landmark_global_starts().to_vec();
        let needle_lm_rel = lm_starts
            .iter()
            .position(|&g| g == 80)
            .expect("Needle group at global pos 80 MUST be retained in Zone 1 landmarks at T=2048!");
        let needle_logical_group = st_lm.zones.sink_groups() + needle_lm_rel;
        let needle_slot_start = needle_logical_group * qsa_cfg.ratio;

        // Measure exact attention mass on needle tokens at pos 2,048 BEFORE appending query
        // (or at logical position 108 after eviction): run query and inspect cached attention weights!
        let _y_lm = forward_sliding(&attn, &indexer, &u_query, &mut kv_lm, &mut idx_lm, &mut st_lm)?;
        let q_logical_pos = kv_lm.current_seq_len() - 1;
        let attn_w_lm = single_query_attn_weights(&attn, &u_query, q_logical_pos, &kv_lm)?;
        // Average attention mass on the needle's 4 tokens across query heads (excluding self-token
        // or including all 109 cached tokens).
        let needle_mass_lm: f32 = attn_w_lm
            .iter()
            .map(|row| row[needle_slot_start..needle_slot_start + 4].iter().sum::<f32>())
            .sum::<f32>()
            / attn_w_lm.len() as f32;

        // Also verify QSA's top-k sparse selector (`select`) explicitly selects the needle group!
        let g_count = kv_lm.current_seq_len() / qsa_cfg.ratio;
        let end_tokens: Vec<u32> = (1..=g_count).map(|j| (j * qsa_cfg.ratio - 1) as u32).collect();
        let idx_pair = Pair::eager(&idx_lm, 0)?;
        let kc_lm = idx_pair.keys(&idx_pair.at(&end_tokens)?)?.squeeze(0)?;
        let planes = Tensor::from_vec(vec![q_logical_pos as u32; 3], (3, 1, 1), &dev)?;
        let (iq_q, _) = indexer.project(&u_query, &attn.rotary_cos_sin(&planes, DType::F32)?)?;
        let sel = select(&iq_q.get(0)?, &kc_lm, &[q_logical_pos], &qsa_cfg)?;
        let qsa_selected_needle = sel[0].contains(&(needle_slot_start as u32));

        // 2. Naive Drop-Tail Sliding Window: S=16, L=0, W=96 (identical total cap=112!).
        let cfg_naive = QsaSlidingWindowConfig::zen7()
            .with_sink_tokens(16)
            .with_landmark_tokens(0)
            .with_window_tokens(96);
        let mut st_naive = QsaSlidingLayerState::new(cfg_naive, qsa_cfg.ratio)?;
        let (mut kv_naive, mut idx_naive) = st_naive.new_bounded_caches();
        for start in (0..2048).step_by(32) {
            let _ = forward_sliding(
                &attn,
                &indexer,
                &u_stream.narrow(1, start, 32)?,
                &mut kv_naive,
                &mut idx_naive,
                &mut st_naive,
            )?;
        }
        let _y_naive = forward_sliding(
            &attn,
            &indexer,
            &u_query,
            &mut kv_naive,
            &mut idx_naive,
            &mut st_naive,
        )?;
        let needle_retained_naive = st_naive.group_global_start.contains(&80);
        let needle_mass_naive: f32 = if needle_retained_naive { 1.0 } else { 0.0 };

        println!(
            "[QSA Landmark Needle Recall @ T=2048 (needle pos=80, cap=112)] \
             landmarks(L=32): retained=true slot={needle_slot_start}..{} qsa_topk_selected={qsa_selected_needle} needle_attn_mass={needle_mass_lm:.4} | \
             naive(L=0): retained={needle_retained_naive} needle_attn_mass={needle_mass_naive:.4}",
            needle_slot_start + 4
        );
        assert!(qsa_selected_needle, "QSA top-k selector must select the retained needle landmark!");
        assert!(
            needle_mass_lm > 0.50,
            "Expected needle attention mass > 0.50 with QSA landmarks, got {needle_mass_lm:.4}"
        );
        assert!(
            !needle_retained_naive,
            "Naive drop-tail window (L=0) should have evicted pos 80 by T=2048"
        );
        Ok(())
    }

    /// Requirement 3c: Attention Sink Stability (`S = 16` vs `S = 0`, identical `cap = 80`)
    /// compared against an un-evicted oracle over `T = 512` tokens.
    #[test]
    fn unlimited_qsa_attention_sink_stability() -> Result<()> {
        use crate::kv_cache::{QsaSlidingLayerState, QsaSlidingWindowConfig};
        let dir = tempfile::tempdir().map_err(hanzo_ml::Error::msg)?;
        // Large top_k so full attention softmax behavior over all cached slots is measured cleanly.
        let qsa_cfg = Config::new(2, 16, 4, 512)?;
        let (attn, indexer, _rotary) = build_sliding_layer(dir.path(), 1024, qsa_cfg, true)?;
        let dev = Device::Cpu;
        let mut rng = StdRng::seed_from_u64(0x7173_a004);

        // Realistic StreamingLLM attention-sink regime (Xiao et al. 2023):
        // - Initial sink tokens [0..16): strong key on unrotated channels 8..12, distinct value.
        // - Filler tokens [16..512): noisy keys on channels 12..16 with large opposing values.
        // - Probe query at T=512: aligns with sink key channels 8..12 (queried against cached
        //   keys `[0..len)` directly, without the probe impersonating a sink token).
        let total = 512usize;
        let mut stream = Vec::with_capacity(total * HIDDEN);
        for t in 0..total {
            let mut v = vec![0.0f32; HIDDEN];
            if t < 16 {
                // Sink tokens: strong key + value in channels 8..12.
                for d in 8..12 {
                    v[d] = 2.0;
                }
            } else {
                // Filler tokens: orthogonal keys on channels 12..16 (and distinct values).
                for d in 12..16 {
                    v[d] = 2.0 + rng.random_range(-0.3f32..0.3);
                }
                v[0] = rng.random_range(-0.5f32..0.5);
            }
            stream.extend_from_slice(&v);
        }
        let u_stream = Tensor::from_vec(stream, (1, total, HIDDEN), &dev)?;
        let mut q_vec = vec![0.0f32; HIDDEN];
        for d in 8..12 {
            q_vec[d] = 2.0;
        }
        let u_probe = Tensor::from_vec(q_vec, (1, 1, HIDDEN), &dev)?;

        // Evaluate attention output & weights of `u_probe` attending strictly over the cached
        // history `kv` (without appending `u_probe` as a fake self-sink).
        let eval_probe = |kv: &KvCache| -> Result<(Vec<f64>, Vec<Vec<f32>>)> {
            let q_pos = kv.current_seq_len();
            let ws = single_query_attn_weights(&attn, &u_probe, q_pos, kv)?;
            let v_cache = kv.v()?.expect("non-empty kv cache"); // [1, kv_heads, L, hd]
            let (heads, kv_heads, hd) = attn.heads();
            let group = heads / kv_heads;
            let v32 = v_cache.squeeze(0)?.to_dtype(DType::F32)?;
            let mut out = vec![0.0f64; heads * hd];
            for h in 0..heads {
                let vh = v32.get(h / group)?.to_vec2::<f32>()?; // [L][hd]
                for (t, &w) in ws[h].iter().enumerate() {
                    for d in 0..hd {
                        out[h * hd + d] += (w as f64) * (vh[t][d] as f64);
                    }
                }
            }
            Ok((out, ws))
        };

        // 0. Un-evicted oracle (cap = 1024 >= 512).
        let cfg_oracle = QsaSlidingWindowConfig::zen7()
            .with_sink_tokens(0)
            .with_landmark_tokens(0)
            .with_window_tokens(1024);
        let mut st_oracle = QsaSlidingLayerState::new(cfg_oracle, qsa_cfg.ratio)?;
        let (mut kv_oracle, mut idx_oracle) = st_oracle.new_bounded_caches();
        let _ = forward_sliding(&attn, &indexer, &u_stream, &mut kv_oracle, &mut idx_oracle, &mut st_oracle)?;
        let (y_oracle, w_oracle) = eval_probe(&kv_oracle)?;

        // 1. With Attention Sinks (S = 16, L = 0, W = 64 -> cap = 80).
        let cfg_sink = QsaSlidingWindowConfig::zen7()
            .with_sink_tokens(16)
            .with_landmark_tokens(0)
            .with_window_tokens(64);
        let mut st_sink = QsaSlidingLayerState::new(cfg_sink, qsa_cfg.ratio)?;
        let (mut kv_sink, mut idx_sink) = st_sink.new_bounded_caches();
        let _ = forward_sliding(&attn, &indexer, &u_stream, &mut kv_sink, &mut idx_sink, &mut st_sink)?;
        let (y_sink, w_sink) = eval_probe(&kv_sink)?;

        // 2. Without Attention Sinks (S = 0, L = 0, W = 80 -> same cap = 80!).
        let cfg_nosink = QsaSlidingWindowConfig::zen7()
            .with_sink_tokens(0)
            .with_landmark_tokens(0)
            .with_window_tokens(80);
        let mut st_nosink = QsaSlidingLayerState::new(cfg_nosink, qsa_cfg.ratio)?;
        let (mut kv_nosink, mut idx_nosink) = st_nosink.new_bounded_caches();
        let _ = forward_sliding(&attn, &indexer, &u_stream, &mut kv_nosink, &mut idx_nosink, &mut st_nosink)?;
        let (y_nosink, w_nosink) = eval_probe(&kv_nosink)?;

        let l2_diff = |av: &[f64], bv: &[f64]| -> f64 {
            av.iter()
                .zip(bv.iter())
                .map(|(x, y)| (x - y) * (x - y))
                .sum::<f64>()
                .sqrt()
        };
        let mean_entropy = |ws: &[Vec<f32>]| -> f64 {
            ws.iter()
                .map(|row| {
                    row.iter()
                        .filter(|&&p| p > 1e-12)
                        .map(|&p| -(p as f64) * (p as f64).ln())
                        .sum::<f64>()
                })
                .sum::<f64>()
                / ws.len() as f64
        };

        let drift_sink = l2_diff(&y_sink, &y_oracle);
        let drift_nosink = l2_diff(&y_nosink, &y_oracle);
        let ent_oracle = mean_entropy(&w_oracle);
        let ent_sink = mean_entropy(&w_sink);
        let ent_nosink = mean_entropy(&w_nosink);
        let sink_mass: f32 = w_sink
            .iter()
            .map(|row| row[0..16].iter().sum::<f32>())
            .sum::<f32>()
            / w_sink.len() as f32;

        println!(
            "[Attention Sink Stability @ T=512 (cap=80)] \
             S=16: l2_drift_vs_oracle={drift_sink:.4e}, entropy={ent_sink:.4} (oracle={ent_oracle:.4}), sink_mass={sink_mass:.4} | \
             S=0:  l2_drift_vs_oracle={drift_nosink:.4e}, entropy={ent_nosink:.4}"
        );
        assert!(
            drift_sink < drift_nosink * 0.25,
            "S=16 must dramatically reduce output drift vs S=0: drift_sink={drift_sink:.4e}, drift_nosink={drift_nosink:.4e}"
        );
        assert!(
            (ent_sink - ent_oracle).abs() < (ent_nosink - ent_oracle).abs(),
            "S=16 entropy ({ent_sink:.4}) must stay closer to oracle ({ent_oracle:.4}) than S=0 ({ent_nosink:.4})"
        );
        Ok(())
    }

    #[test]
    fn zen8_ttt_step0_identity_is_bit_exact() -> Result<()> {
        use crate::kv_cache::{
            QsaSlidingLayerState, QsaSlidingWindowConfig, Zen8TttConfig, Zen8TttLayerState,
            Zen8TttLayerWeights,
        };
        let dir = tempfile::tempdir().map_err(hanzo_ml::Error::msg)?;
        let qsa_cfg = Config::new(2, 16, 4, 32)?;
        let (attn, indexer, _rotary) = build_sliding_layer(dir.path(), 256, qsa_cfg, false)?;
        let dev = Device::Cpu;
        let mut rng = StdRng::seed_from_u64(0x5a65_6e38);

        let sw_cfg = QsaSlidingWindowConfig::zen7()
            .with_sink_tokens(8)
            .with_landmark_tokens(8)
            .with_window_tokens(32); // cap = 48

        let ttt_cfg = Zen8TttConfig::zen8()
            .with_num_heads(2)
            .with_mem_head_dim(16)
            .with_mem_ff_dim(128);
        // Zero-initialized gamma_ttt = 0.0 -> Step-0 exact Zen 7 identity!
        let ttt_weights = Zen8TttLayerWeights::new_orthogonal(HIDDEN, &ttt_cfg, &dev, 202603)?;

        // Stream 96 tokens (2x cap=48) including a repeated structured early motif so evictions
        // AND Kai-accepted fast-weight mutations actually happen while gamma_ttt == 0.0!
        let motif: Vec<f32> = (0..4 * HIDDEN)
            .map(|_| rng.random_range(-0.8f32..0.8))
            .collect();
        let mut stream_data = Vec::with_capacity(96 * HIDDEN);
        for _ in 0..8 {
            stream_data.extend_from_slice(&motif); // 32 structured tokens (evicted!)
        }
        for _ in 0..64 * HIDDEN {
            stream_data.push(rng.random_range(-0.8f32..0.8));
        }
        let u_stream = Tensor::from_vec(stream_data, (1, 96, HIDDEN), &dev)?;

        // Arm A: Plain Unlimited QSA (Zen 8 TTT OFF)
        let mut st_plain = QsaSlidingLayerState::new(sw_cfg, qsa_cfg.ratio)?;
        let (mut kv_plain, mut idx_plain) = st_plain.new_bounded_caches();
        let y_plain = forward_sliding(
            &attn,
            &indexer,
            &u_stream,
            &mut kv_plain,
            &mut idx_plain,
            &mut st_plain,
        )?;

        // Arm B: Unlimited QSA + Zen 8 TTT with gamma_ttt = 0.0
        let mut st_z8 = QsaSlidingLayerState::new(sw_cfg, qsa_cfg.ratio)?;
        let (mut kv_z8, mut idx_z8) = st_z8.new_bounded_caches();
        let mut ttt_state = Zen8TttLayerState::new(&ttt_weights, ttt_cfg, 1)?;
        let y_z8 = forward_sliding_with_ttt(
            &attn,
            &indexer,
            &u_stream,
            &mut kv_z8,
            &mut idx_z8,
            &mut st_z8,
            &ttt_weights,
            &mut ttt_state,
        )?;

        let diff_vec = y_z8
            .to_dtype(DType::F32)?
            .sub(&y_plain.to_dtype(DType::F32)?)?
            .abs()?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let max_diff = diff_vec.into_iter().fold(0.0f32, f32::max);
        println!(
            "[Zen8 Step-0 Identity] evictions={} ttt_absorbed_tokens={} max_abs_diff={max_diff:.3e}",
            st_z8.evictions, ttt_state.tokens_absorbed
        );
        assert!(st_z8.evictions > 0, "must have crossed eviction boundary");
        assert!(
            ttt_state.evictions_accepted > 0,
            "structured evicted chunks must have mutated fast weights even at Step-0"
        );
        assert_eq!(
            max_diff, 0.0,
            "gamma_ttt = 0.0 must be bit-exact 0.0 vs plain Unlimited QSA, got {max_diff:.3e}"
        );
        Ok(())
    }

    #[test]
    fn zen8_ttt_eviction_recall_beats_plain_sliding_window_beyond_cap() -> Result<()> {
        use crate::kv_cache::{
            QsaSlidingLayerState, QsaSlidingWindowConfig, Zen8TttConfig, Zen8TttLayerState,
            Zen8TttLayerWeights,
        };
        let dir = tempfile::tempdir().map_err(hanzo_ml::Error::msg)?;
        let qsa_cfg = Config::new(2, 16, 4, 32)?;
        let (attn, indexer, _rotary) = build_sliding_layer(dir.path(), 256, qsa_cfg, false)?;
        let dev = Device::Cpu;
        let mut rng = StdRng::seed_from_u64(0x7a38_0042);

        // S = 8 sinks, L = 0 landmarks (so evicted Zone 2 tokens are genuinely lost by plain QSA),
        // W = 32 window -> cap = 40.
        let sw_cfg = QsaSlidingWindowConfig::zen7()
            .with_sink_tokens(8)
            .with_landmark_tokens(0)
            .with_window_tokens(32);

        let ttt_cfg = Zen8TttConfig::zen8()
            .with_num_heads(4)
            .with_mem_head_dim(8)
            .with_mem_ff_dim(128)
            .with_evict_chunk_tokens(16)
            .with_inner_lr(1.0)
            .with_inner_steps(4)
            .with_max_gate(2.5);
        // Activate Zen 8 readout gate (`gamma_ttt = 1.0`, open on retrieval hits).
        let mut ttt_weights = Zen8TttLayerWeights::new_orthogonal(HIDDEN, &ttt_cfg, &dev, 202607)?
            .with_gamma_ttt(1.0)?;
        ttt_weights.gate_b = Tensor::from_vec(vec![0.5f32], (1,), &dev)?;
        ttt_weights.gate_r_weight = Tensor::from_vec(vec![2.0f32], (1,), &dev)?;

        // Construct stream of length 88 (> 2x cap = 40):
        //   [0..8)   : Sink tokens
        //   [8..24)  : Early structured associative episode: 4x repeated (k_needle, v_needle, k_aux, v_aux)
        //              -> lands in Zone 2, then gets EVICTED once stream passes token 40!
        //   [24..88) : 64 random filler tokens -> completely flushes [8..24) out of Zone 2!
        let make_unit = |rng: &mut StdRng| -> Vec<f32> {
            let mut v: Vec<f32> = (0..HIDDEN)
                .map(|_| rng.random_range(-1.0f32..1.0))
                .collect();
            let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-8);
            for x in &mut v {
                *x /= norm;
            }
            v
        };
        let k_needle = make_unit(&mut rng);
        let v_needle = make_unit(&mut rng);
        let k_aux = make_unit(&mut rng);
        let v_aux = make_unit(&mut rng);

        let mut stream_data = Vec::with_capacity(88 * HIDDEN);
        for _ in 0..8 {
            stream_data.extend_from_slice(&make_unit(&mut rng));
        }
        for _ in 0..4 {
            stream_data.extend_from_slice(&k_needle);
            stream_data.extend_from_slice(&v_needle);
            stream_data.extend_from_slice(&k_aux);
            stream_data.extend_from_slice(&v_aux);
        }
        for _ in 0..64 {
            stream_data.extend_from_slice(&make_unit(&mut rng));
        }
        let u_stream = Tensor::from_vec(stream_data, (1, 88, HIDDEN), &dev)?;
        let u_query = Tensor::from_vec(k_needle.clone(), (1, 1, HIDDEN), &dev)?;

        // Stream through Plain Unlimited QSA (no TTT)
        let mut st_plain = QsaSlidingLayerState::new(sw_cfg, qsa_cfg.ratio)?;
        let (mut kv_plain, mut idx_plain) = st_plain.new_bounded_caches();
        let _ = forward_sliding(
            &attn,
            &indexer,
            &u_stream,
            &mut kv_plain,
            &mut idx_plain,
            &mut st_plain,
        )?;
        let y_plain_q = forward_sliding(
            &attn,
            &indexer,
            &u_query,
            &mut kv_plain,
            &mut idx_plain,
            &mut st_plain,
        )?;

        // Stream through Unlimited QSA + Zen 8 Kai-Gated Eviction-to-TTT-MLP
        let mut st_z8 = QsaSlidingLayerState::new(sw_cfg, qsa_cfg.ratio)?;
        let (mut kv_z8, mut idx_z8) = st_z8.new_bounded_caches();
        let mut ttt_state = Zen8TttLayerState::new(&ttt_weights, ttt_cfg, 1)?;
        let _ = forward_sliding_with_ttt(
            &attn,
            &indexer,
            &u_stream,
            &mut kv_z8,
            &mut idx_z8,
            &mut st_z8,
            &ttt_weights,
            &mut ttt_state,
        )?;
        let y_z8_q = forward_sliding_with_ttt(
            &attn,
            &indexer,
            &u_query,
            &mut kv_z8,
            &mut idx_z8,
            &mut st_z8,
            &ttt_weights,
            &mut ttt_state,
        )?;

        // Compare cosine similarity & unit-normalized MSE against the evicted target `v_needle`!
        let v_target = Tensor::from_vec(v_needle, (1, 1, HIDDEN), &dev)?;
        let cos = |a: &Tensor, b: &Tensor| -> Result<f32> {
            let av = a.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            let bv = b.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            let dot: f64 = av.iter().zip(&bv).map(|(&x, &y)| (x as f64) * (y as f64)).sum();
            let na = av.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt().max(1e-12);
            let nb = bv.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt().max(1e-12);
            Ok((dot / (na * nb)) as f32)
        };
        let norm_mse = |a: &Tensor, b: &Tensor| -> Result<f32> {
            let av = a.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            let bv = b.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            let na = av.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt().max(1e-12);
            let nb = bv.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt().max(1e-12);
            let mse = av
                .iter()
                .zip(&bv)
                .map(|(&x, &y)| ((x as f64) / na - (y as f64) / nb).powi(2))
                .sum::<f64>()
                / (av.len() as f64);
            Ok(mse as f32)
        };

        // Check BOTH the direct TTT fast-weight recall AND the combined QSA+TTT layer output!
        let ttt_delta_q = y_z8_q.sub(&y_plain_q)?;
        let cos_plain = cos(&y_plain_q, &v_target)?;
        let cos_z8_out = cos(&y_z8_q, &v_target)?;
        let cos_z8_delta = cos(&ttt_delta_q, &v_target)?;
        let mse_plain = norm_mse(&y_plain_q, &v_target)?;
        let mse_z8_out = norm_mse(&y_z8_q, &v_target)?;

        println!(
            "[Zen8 Beyond-Cap Eviction Recall @ T=88 (cap=40)] \
             accepted={} rejected_kai={} absorbed_toks={} | \
             plain_QSA: cos={cos_plain:.4} norm_mse={mse_plain:.6} | \
             Zen8_TTT_out: cos={cos_z8_out:.4} norm_mse={mse_z8_out:.6} (ttt_delta_cos={cos_z8_delta:.4})",
            ttt_state.evictions_accepted,
            ttt_state.evictions_rejected_kai,
            ttt_state.tokens_absorbed,
        );
        assert!(
            ttt_state.evictions_accepted >= 1,
            "structured evicted episode must be accepted by Kai gate"
        );
        assert!(
            ttt_state.evictions_rejected_kai >= 1,
            "random filler evictions must be rejected by Kai gate without overwriting memory"
        );
        assert!(
            cos_z8_delta > 0.85,
            "Zen 8 TTT fast-weight readout must recover evicted v_needle (cos={cos_z8_delta:.4})"
        );
        assert!(
            cos_z8_out > cos_plain + 0.35,
            "Zen 8 QSA+TTT output must strongly beat plain Unlimited QSA on evicted recall ({cos_z8_out:.4} vs {cos_plain:.4})"
        );
        assert!(
            mse_z8_out < mse_plain * 0.65,
            "Zen 8 QSA+TTT normalized MSE ({mse_z8_out:.6}) must be much lower than plain QSA ({mse_plain:.6})"
        );
        Ok(())
    }
}
