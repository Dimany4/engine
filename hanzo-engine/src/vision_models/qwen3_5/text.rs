#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use std::{
    collections::HashMap,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
};

use hanzo_ml::{DType, Device, Module, Result, Tensor, D};
use hanzo_nn::Embedding;
use hanzo_quant::{
    ColumnParallelLayer, QuantMethod, QuantizedConfig, ReplicatedLayer, RowParallelLayer,
    ShardedVarBuilder,
};

use super::config::{LayerType, TextConfig};
use crate::{
    attention::{AttentionMask, SdpaParams},
    device_map::{DeviceMappedMask, DeviceMapper},
    kv_cache::{
        HybridCache, HybridCacheConfig, HybridLayerCache, HybridLayerType, RecurrentLayerConfig,
    },
    layers::{self, GemmaRmsNorm, Qwen3VLRotaryEmbedding, Sdpa},
    models::gdn::{
        forward_pooled, GatedDeltaNet, GdnConfig, GdnLayerCache, GdnWeightMode, PoolSlots,
    },
    paged_attention::{
        AttentionImplementation, KvLayers, ModelConfigLike, ModelConfigMetadata, PagedAttention,
    },
    pipeline::{
        text_models_inputs_processor::{FlashParams, PagedAttentionInputMetadata},
        EitherCache, IsqModel, KvCache, ModelForwardContext, NormalLoadingMetadata,
    },
    utils::{progress::NiceProgressBar, unvarbuilder::UnVarBuilder},
};

impl GdnConfig for TextConfig {
    fn hidden_size(&self) -> usize {
        self.hidden_size
    }
    fn rms_norm_eps(&self) -> f64 {
        self.rms_norm_eps
    }
    fn linear_conv_kernel_dim(&self) -> usize {
        self.linear_conv_kernel_dim
    }
    fn linear_key_head_dim(&self) -> usize {
        self.linear_key_head_dim
    }
    fn linear_value_head_dim(&self) -> usize {
        self.linear_value_head_dim
    }
    fn linear_num_key_heads(&self) -> usize {
        self.linear_num_key_heads
    }
    fn linear_num_value_heads(&self) -> usize {
        self.linear_num_value_heads
    }
    fn quantization_config(&self) -> &Option<QuantizedConfig> {
        &self.quantization_config
    }
}

// ====================== Full Attention layer with MRoPE ======================

#[allow(dead_code)]
pub(super) struct FullAttention {
    q_proj: Arc<dyn QuantMethod>,
    k_proj: Arc<dyn QuantMethod>,
    v_proj: Arc<dyn QuantMethod>,
    o_proj: Arc<dyn QuantMethod>,
    q_norm: GemmaRmsNorm,
    k_norm: GemmaRmsNorm,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    rotary_emb: Arc<Qwen3VLRotaryEmbedding>,
    paged_attn: Option<PagedAttention>,
    sdpa_params: SdpaParams,
}

impl FullAttention {
    #[allow(clippy::too_many_arguments)]
    fn load(
        vb: ShardedVarBuilder,
        cfg: &TextConfig,
        mapper: &dyn DeviceMapper,
        layer_idx: usize,
        loading_isq: bool,
        rotary_emb: Arc<Qwen3VLRotaryEmbedding>,
        paged_attn: Option<PagedAttention>,
        comm: &Arc<hanzo_quant::Comm>,
        add_unit_offset: bool,
    ) -> Result<Self> {
        Self::load_parts(
            mapper.set_device(layer_idx, vb.clone(), loading_isq),
            mapper.set_device(layer_idx, vb, false),
            cfg,
            rotary_emb,
            paged_attn,
            comm,
            add_unit_offset,
        )
    }

    /// Load from varbuilders already placed on their device: `vb_quant` carries the projections
    /// (quantized under ISQ), `vb_plain` the norms.
    fn load_parts(
        vb_quant: ShardedVarBuilder,
        vb_plain: ShardedVarBuilder,
        cfg: &TextConfig,
        rotary_emb: Arc<Qwen3VLRotaryEmbedding>,
        paged_attn: Option<PagedAttention>,
        comm: &Arc<hanzo_quant::Comm>,
        add_unit_offset: bool,
    ) -> Result<Self> {
        let vb_sa = vb_quant.pp("self_attn");
        let num_heads = cfg.num_attention_heads;
        let num_kv_heads = cfg.num_key_value_heads;
        let head_dim = cfg.head_dim;

        // q_proj outputs num_heads * head_dim * 2 (doubled for gate)
        let q_proj = ColumnParallelLayer::new(
            cfg.hidden_size,
            num_heads * head_dim * 2,
            &cfg.quantization_config,
            false,
            comm,
            vb_sa.pp("q_proj"),
        )?;
        let kv_shard = hanzo_quant::compute_kv_shard(num_kv_heads, head_dim, comm)?;
        let k_proj = ColumnParallelLayer::new_with_shard(
            cfg.hidden_size,
            num_kv_heads * head_dim,
            &cfg.quantization_config,
            false,
            comm,
            kv_shard,
            vb_sa.pp("k_proj"),
        )?;
        let v_proj = ColumnParallelLayer::new_with_shard(
            cfg.hidden_size,
            num_kv_heads * head_dim,
            &cfg.quantization_config,
            false,
            comm,
            kv_shard,
            vb_sa.pp("v_proj"),
        )?;
        let o_proj = RowParallelLayer::new(
            num_heads * head_dim,
            cfg.hidden_size,
            &cfg.quantization_config,
            false,
            comm,
            vb_sa.pp("o_proj"),
        )?;

        let vb_sa_norms = vb_plain.pp("self_attn");
        let q_norm = GemmaRmsNorm::new_with_offset(
            head_dim,
            cfg.rms_norm_eps,
            add_unit_offset,
            vb_sa_norms.pp("q_norm"),
        )?;
        let k_norm = GemmaRmsNorm::new_with_offset(
            head_dim,
            cfg.rms_norm_eps,
            add_unit_offset,
            vb_sa_norms.pp("k_norm"),
        )?;

        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm,
            k_norm,
            num_heads: num_heads / comm.world_size(),
            num_kv_heads: (num_kv_heads / comm.world_size()).max(1),
            head_dim,
            rotary_emb,
            paged_attn,
            sdpa_params: SdpaParams {
                n_kv_groups: hanzo_quant::compute_n_kv_groups(num_kv_heads, num_heads, comm)?,
                softcap: None,
                softmax_scale: 1.0 / (head_dim as f32).sqrt(),
                sliding_window: None,
                sinks: None,
            },
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        x: &Tensor,
        attention_mask: &AttentionMask,
        cos_sin: &(Tensor, Tensor),
        kv_cache: &mut KvCache,
        metadata: Option<((Tensor, Tensor), &PagedAttentionInputMetadata)>,
        flash_params: &FlashParams,
    ) -> Result<Tensor> {
        let (b_sz, seq_len, _) = x.dims3()?;
        let (q_gate, k, v) =
            crate::ops::qkv_projections(x, &*self.q_proj, &*self.k_proj, &*self.v_proj)?;
        // Split q_gate into q and gate
        let q_gate = q_gate.reshape((b_sz, seq_len, self.num_heads, self.head_dim * 2))?;
        let q = q_gate.narrow(D::Minus1, 0, self.head_dim)?;
        let gate = q_gate.narrow(D::Minus1, self.head_dim, self.head_dim)?;
        let gate = gate.reshape((b_sz, seq_len, self.num_heads * self.head_dim))?;

        // Reshape to (batch, heads, seq, head_dim)
        let (mut q, mut k, v) = if seq_len != 1 {
            let q = q.transpose(1, 2)?;
            let k = k
                .reshape((b_sz, seq_len, self.num_kv_heads, self.head_dim))?
                .transpose(1, 2)?;
            let v = v
                .reshape((b_sz, seq_len, self.num_kv_heads, self.head_dim))?
                .transpose(1, 2)?;
            (q, k, v)
        } else {
            let q = q.reshape((b_sz, self.num_heads, seq_len, self.head_dim))?;
            let k = k.reshape((b_sz, self.num_kv_heads, seq_len, self.head_dim))?;
            let v = v.reshape((b_sz, self.num_kv_heads, seq_len, self.head_dim))?;
            (q, k, v)
        };

        (q, k) = self.rotary_emb.forward_qk_norm(
            cos_sin,
            &q,
            &k,
            self.q_norm.weight(),
            self.k_norm.weight(),
            self.q_norm.eps(),
            self.k_norm.eps(),
        )?;

        // Standard attention
        let mut y = match &self.paged_attn {
            Some(paged_attn) => match metadata {
                Some(((key_cache, value_cache), input_metadata)) => paged_attn.forward(
                    &q,
                    &k,
                    &v,
                    attention_mask,
                    Some(key_cache),
                    Some(value_cache),
                    input_metadata,
                    &self.sdpa_params,
                    Some(flash_params),
                )?,
                None => {
                    let input_metadata = PagedAttentionInputMetadata::dummy(q.device())?;
                    assert!(!matches!(attention_mask, AttentionMask::None));
                    paged_attn.forward(
                        &q,
                        &k,
                        &v,
                        attention_mask,
                        None,
                        None,
                        &input_metadata,
                        &self.sdpa_params,
                        Some(flash_params),
                    )?
                }
            },
            None => {
                let (cache_k, cache_v) = kv_cache.append(&k, &v)?;
                Sdpa.run_attention(
                    &q,
                    &cache_k,
                    &cache_v,
                    attention_mask,
                    Some(flash_params),
                    &self.sdpa_params,
                )?
            }
        };

        y = if !matches!(attention_mask, AttentionMask::None) {
            y.transpose(1, 2)?.reshape((b_sz, seq_len, ()))?
        } else {
            y.reshape((b_sz, seq_len, ()))?
        };

        // Apply output gate: y = y * sigmoid(gate)
        let gate = hanzo_nn::ops::sigmoid(&gate.to_dtype(y.dtype())?)?;
        y = y.broadcast_mul(&gate)?;

        let res = self.o_proj.forward(&y)?;
        Ok(res)
    }
}

// ====================== Dense MLP ======================

#[derive(Clone)]
struct Mlp {
    gate_proj: Arc<dyn QuantMethod>,
    up_proj: Arc<dyn QuantMethod>,
    down_proj: Arc<dyn QuantMethod>,
    act_fn: crate::layers::Activation,
}

impl Mlp {
    fn new(
        vb: ShardedVarBuilder,
        hidden_size: usize,
        intermediate_size: usize,
        quant_config: &Option<hanzo_quant::QuantizedConfig>,
        act_fn: crate::layers::Activation,
        comm: &Arc<hanzo_quant::Comm>,
    ) -> Result<Self> {
        let gate_proj = ColumnParallelLayer::new(
            hidden_size,
            intermediate_size,
            quant_config,
            false,
            comm,
            vb.pp("gate_proj"),
        )?;
        let up_proj = ColumnParallelLayer::new(
            hidden_size,
            intermediate_size,
            quant_config,
            false,
            comm,
            vb.pp("up_proj"),
        )?;
        let down_proj = RowParallelLayer::new(
            intermediate_size,
            hidden_size,
            quant_config,
            false,
            comm,
            vb.pp("down_proj"),
        )?;
        Ok(Self {
            gate_proj,
            up_proj,
            down_proj,
            act_fn,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let gate = self.gate_proj.forward(xs)?;
        let up = self.up_proj.forward(xs)?;
        let activated = crate::ops::mul_and_act(&gate, &up, self.act_fn)?;
        let res = self.down_proj.forward(&activated)?;
        Ok(res)
    }

    fn get_isq_layers(&mut self) -> Vec<&mut Arc<dyn QuantMethod>> {
        vec![&mut self.gate_proj, &mut self.up_proj, &mut self.down_proj]
    }
}

// ====================== Decoder Layer ======================

pub(super) enum LayerImpl {
    FullAttention(FullAttention),
    LinearAttention(GatedDeltaNet),
}

pub(super) struct DecoderLayer {
    layer_impl: LayerImpl,
    input_layernorm: GemmaRmsNorm,
    post_attention_layernorm: GemmaRmsNorm,
    mlp: Mlp,
}

impl DecoderLayer {
    /// One full-attention block off varbuilders already placed on their device: the geometry the
    /// main stack's attention layers use, with no device mapping of its own.
    pub(super) fn load_full_attention(
        vb_quant: ShardedVarBuilder,
        vb_plain: ShardedVarBuilder,
        cfg: &TextConfig,
        rotary_emb: Arc<Qwen3VLRotaryEmbedding>,
        paged_attn: Option<PagedAttention>,
        comm: &Arc<hanzo_quant::Comm>,
        add_unit_offset: bool,
    ) -> Result<Self> {
        Ok(Self {
            layer_impl: LayerImpl::FullAttention(FullAttention::load_parts(
                vb_quant.clone(),
                vb_plain.clone(),
                cfg,
                rotary_emb,
                paged_attn,
                comm,
                add_unit_offset,
            )?),
            input_layernorm: GemmaRmsNorm::new_with_offset(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                add_unit_offset,
                vb_plain.pp("input_layernorm"),
            )?,
            post_attention_layernorm: GemmaRmsNorm::new_with_offset(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                add_unit_offset,
                vb_plain.pp("post_attention_layernorm"),
            )?,
            mlp: Mlp::new(
                vb_quant.pp("mlp"),
                cfg.hidden_size,
                cfg.intermediate_size,
                &cfg.quantization_config,
                cfg.hidden_act,
                comm,
            )?,
        })
    }

    /// The rotary embedding of a full-attention block; `None` for a linear-attention one.
    pub(super) fn rotary_emb(&self) -> Option<&Arc<Qwen3VLRotaryEmbedding>> {
        match &self.layer_impl {
            LayerImpl::FullAttention(attn) => Some(&attn.rotary_emb),
            LayerImpl::LinearAttention(_) => None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_attention(
        &self,
        x: &Tensor,
        attention_mask: &AttentionMask,
        cos_sin: &(Tensor, Tensor),
        kv_cache: &mut KvCache,
        metadata: Option<((Tensor, Tensor), &PagedAttentionInputMetadata)>,
        flash_params: &FlashParams,
    ) -> Result<Tensor> {
        let attn = match &self.layer_impl {
            LayerImpl::FullAttention(attn) => attn,
            _ => hanzo_ml::bail!("Expected full attention layer"),
        };
        let residual = x;
        let x = self.input_layernorm.forward(x)?;
        let attn_out = attn.forward(
            &x,
            attention_mask,
            cos_sin,
            kv_cache,
            metadata,
            flash_params,
        )?;
        let x = (attn_out + residual)?;
        let residual = &x;
        let normed = self.post_attention_layernorm.forward(&x)?;
        let ffn_out = self.mlp.forward(&normed)?;
        ffn_out + residual
    }

    fn forward_linear(&self, x: &Tensor, cache: &mut GdnLayerCache) -> Result<Tensor> {
        let gdn = match &self.layer_impl {
            LayerImpl::LinearAttention(gdn) => gdn,
            _ => hanzo_ml::bail!("Expected linear attention layer"),
        };
        let residual = x;
        let x = self.input_layernorm.forward(x)?;
        let gdn_out = gdn.forward(&x, cache)?;
        let x = (gdn_out + residual)?;
        let residual = &x;
        let normed = self.post_attention_layernorm.forward(&x)?;
        let ffn_out = self.mlp.forward(&normed)?;
        ffn_out + residual
    }
}

// ====================== Text Model ======================

/// What the MTP head reads from the target: the final-norm hidden state of every logit row of
/// the last forward, `[batch, rows, hidden]`, and those rows' MRoPE positions, `[batch, rows, 3]`.
#[derive(Clone)]
pub(super) struct SpecCapture {
    pub(super) hidden: Tensor,
    pub(super) positions: Tensor,
}

#[derive(Clone)]
enum TextEmbedding {
    Dense(Embedding),
    Afq(Arc<hanzo_quant::AfqLayer>),
}

impl TextEmbedding {
    fn forward(&self, input_ids: &Tensor, dtype: DType) -> Result<Tensor> {
        match self {
            Self::Dense(emb) => emb.forward(input_ids),
            Self::Afq(afq) => afq.embed(input_ids, dtype),
        }
    }
}

pub struct Qwen3_5TextModel {
    embed_tokens: TextEmbedding,
    pub(super) norm: GemmaRmsNorm,
    layers: Vec<DecoderLayer>,
    layer_types: Vec<LayerType>,
    kv_layers: Vec<usize>,
    mapper: Box<dyn DeviceMapper + Send + Sync>,
    lm_head: Arc<dyn QuantMethod>,
    pub(super) cache: EitherCache,
    pub(super) cfg: ModelConfigMetadata,
    pub(super) device: Device,
    pub(super) dtype: DType,
    pub(super) max_seq_len: usize,
    /// Hidden-state capture for a parallel-block draft (DFlash). Off by default.
    pub(super) spec_capture: crate::speculative::HiddenPrefixCapture,
    /// What the MTP head reads from the last forward. Off by default.
    last_spec: Mutex<Option<SpecCapture>>,
    store_spec: AtomicBool,
}

impl Qwen3_5TextModel {
    pub fn new(
        cfg: &TextConfig,
        vb: ShardedVarBuilder,
        tie: bool,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        let mapper = normal_loading_metadata.mapper;
        let (vb_lm, vb_m) = if vb.contains_tensor("language_model.model.embed_tokens.weight")
            || vb.contains_tensor("language_model.model.embed_tokens.scales")
        {
            let lm = vb.pp("language_model");
            (lm.clone(), lm.pp("model"))
        } else {
            (vb.clone(), vb.pp("model").pp("language_model"))
        };

        // Pre-sanitized MLX checkpoints store channels-last `[conv_dim, kernel, 1]` Conv1d weights
        // and have already added `+1.0` to all Gemma-style RMSNorm weights.
        let add_unit_offset = vb_m
            .pp("layers.0.linear_attn")
            .get(
                (cfg.linear_conv_dim(), cfg.linear_conv_kernel_dim, 1),
                "conv1d.weight",
            )
            .is_err();

        let mut cfg = cfg.clone();
        if let Some(ref mut qcfg) = cfg.quantization_config {
            qcfg.with_afq_module_specs(&cfg.modules);
        }
        let cfg = &cfg;

        let vb_embed = mapper.set_nm_device(vb_m.pp("embed_tokens"), false);
        let embed_tokens = match cfg.quantization_config.as_ref() {
            Some(q)
                if q.afq_at(&vb_embed.prefix()).is_some() && vb_embed.contains_tensor("scales") =>
            {
                TextEmbedding::Afq(hanzo_quant::AfqLayer::afq_embed(
                    cfg.vocab_size,
                    cfg.hidden_size,
                    q,
                    vb_embed,
                )?)
            }
            _ => TextEmbedding::Dense(layers::embedding(
                cfg.vocab_size,
                cfg.hidden_size,
                vb_embed,
                &cfg.quantization_config,
            )?),
        };

        let layer_types = cfg.layer_types();

        // Create MRoPE embeddings (one per device, using rot_dim not head_dim)
        let rot_dim = cfg.rot_dim();
        let mut ropes = HashMap::new();
        for (layer_idx, layer_type) in layer_types.iter().enumerate() {
            if *layer_type != LayerType::FullAttention {
                continue;
            }
            let device = mapper
                .device_for(layer_idx, false)
                .unwrap_or(&normal_loading_metadata.real_device);
            ropes.entry(device.location()).or_insert_with(|| {
                Arc::new(
                    Qwen3VLRotaryEmbedding::new(
                        cfg.rope_theta() as f32,
                        rot_dim,
                        device,
                        cfg.mrope_section().to_vec(),
                    )
                    .expect("Failed to create rotary embedding"),
                )
            });
        }

        let vb_l = vb_m.pp("layers");
        let layers = NiceProgressBar::<_, 'b'>(
            0..cfg.num_hidden_layers,
            "Loading repeating layers",
            &normal_loading_metadata.multi_progress,
        )
        .par_iter_if_isq(|layer_idx| {
            let comm = mapper.get_comm_for(layer_idx)?;

            let layer_impl = match layer_types[layer_idx] {
                LayerType::FullAttention => {
                    let device = mapper
                        .device_for(layer_idx, false)
                        .unwrap_or(&normal_loading_metadata.real_device);
                    let rotary_emb = ropes
                        .get(&device.location())
                        .expect("No RoPE for device location!")
                        .clone();
                    let paged_attn = match &attention_mechanism {
                        AttentionImplementation::Eager => None,
                        AttentionImplementation::PagedAttention => {
                            Some(PagedAttention::new(cfg.head_dim, device, None)?)
                        }
                    };
                    LayerImpl::FullAttention(FullAttention::load(
                        vb_l.pp(layer_idx),
                        cfg,
                        &*mapper,
                        layer_idx,
                        normal_loading_metadata.loading_isq,
                        rotary_emb,
                        paged_attn,
                        &comm,
                        add_unit_offset,
                    )?)
                }
                LayerType::LinearAttention => LayerImpl::LinearAttention(GatedDeltaNet::load(
                    vb_l.pp(layer_idx),
                    cfg as &dyn GdnConfig,
                    &*mapper,
                    layer_idx,
                    normal_loading_metadata.loading_isq,
                    &comm,
                    GdnWeightMode::MergedWithFallback,
                )?),
            };

            let input_layernorm = GemmaRmsNorm::new_with_offset(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                add_unit_offset,
                mapper.set_device(layer_idx, vb_l.pp(layer_idx).pp("input_layernorm"), false),
            )?;
            let post_attention_layernorm = GemmaRmsNorm::new_with_offset(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                add_unit_offset,
                mapper.set_device(
                    layer_idx,
                    vb_l.pp(layer_idx).pp("post_attention_layernorm"),
                    false,
                ),
            )?;

            let mlp = Mlp::new(
                mapper.set_device(
                    layer_idx,
                    vb_l.pp(layer_idx).pp("mlp"),
                    normal_loading_metadata.loading_isq,
                ),
                cfg.hidden_size,
                cfg.intermediate_size,
                &cfg.quantization_config,
                cfg.hidden_act,
                &comm,
            )?;

            Ok(DecoderLayer {
                layer_impl,
                input_layernorm,
                post_attention_layernorm,
                mlp,
            })
        })?;

        let norm = GemmaRmsNorm::new_with_offset(
            cfg.hidden_size,
            cfg.rms_norm_eps,
            add_unit_offset,
            mapper.set_nm_device(vb_m.pp("norm"), false),
        )?;
        let lm_head: Arc<dyn QuantMethod> = if !tie {
            ReplicatedLayer::new(
                cfg.hidden_size,
                cfg.vocab_size,
                &cfg.quantization_config,
                false,
                mapper.set_nm_device(vb_lm.pp("lm_head"), normal_loading_metadata.loading_isq),
            )?
        } else {
            match &embed_tokens {
                TextEmbedding::Afq(afq) => afq.clone() as Arc<dyn QuantMethod>,
                TextEmbedding::Dense(emb) => ReplicatedLayer::from_linear(hanzo_nn::Linear::new(
                    mapper.cast_nm_device(emb.embeddings(), normal_loading_metadata.loading_isq)?,
                    None,
                ))?,
            }
        };

        // Create pipeline hybrid cache
        let pipeline_layer_types: Vec<HybridLayerType> = layer_types
            .iter()
            .map(|lt| match lt {
                LayerType::FullAttention => HybridLayerType::Attention,
                LayerType::LinearAttention => HybridLayerType::Recurrent,
            })
            .collect();

        let hybrid_cache_config = HybridCacheConfig::uniform(
            pipeline_layer_types,
            cfg.max_position_embeddings,
            RecurrentLayerConfig {
                conv_dim: cfg.linear_conv_dim(),
                conv_width: cfg.linear_conv_kernel_dim,
                state_dims: vec![
                    cfg.linear_num_value_heads,
                    cfg.linear_key_head_dim,
                    cfg.linear_value_head_dim,
                ],
                conv_dtype: vb_m.dtype(),
                state_dtype: DType::F32,
            },
        );

        let pipeline_cache = Arc::new(Mutex::new(
            HybridCache::new(hybrid_cache_config, &normal_loading_metadata.real_device).map_err(
                |e| hanzo_ml::Error::Msg(format!("Failed to create hybrid cache: {}", e)),
            )?,
        ));

        Ok(Self {
            embed_tokens,
            norm,
            layers,
            layer_types: layer_types.clone(),
            kv_layers: cfg.attention_layers(),
            lm_head,
            cache: EitherCache::Hybrid(pipeline_cache),
            max_seq_len: cfg.max_position_embeddings,
            spec_capture: crate::speculative::HiddenPrefixCapture::default(),
            last_spec: Mutex::new(None),
            store_spec: AtomicBool::new(false),
            cfg: ModelConfigMetadata {
                max_seq_len: cfg.max_position_embeddings,
                num_layers: cfg.num_hidden_layers,
                hidden_size: cfg.hidden_size,
                num_attn_heads: cfg.num_attention_heads / mapper.get_comm_for(0)?.world_size(),
                num_kv_heads: (cfg.num_key_value_heads / mapper.get_comm_for(0)?.world_size())
                    .max(1),
                sliding_window: None,
                k_head_dim: cfg.head_dim,
                v_head_dim: cfg.head_dim,
                kv_cache_layout: crate::paged_attention::KvCacheLayout::Standard,
            },
            device: normal_loading_metadata.real_device.clone(),
            dtype: vb.dtype(),
            mapper,
        })
    }

    pub fn embed_tokens(&self, input_ids: &Tensor) -> Result<Tensor> {
        self.embed_tokens.forward(input_ids, self.dtype)
    }

    pub(super) fn model_config_like(&self) -> Arc<dyn ModelConfigLike + Send + Sync> {
        Arc::new(KvLayers::new(self.cfg.clone(), self.kv_layers.clone()))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_embeds(
        &self,
        mut xs: Tensor,
        attention_mask: &AttentionMask,
        position_ids: &Tensor,
        seqlen_offsets: &[usize],
        ctx: &ModelForwardContext<'_>,
        visual_pos_masks: Option<&Tensor>,
        deepstack_visual_embeds: Option<&[Tensor]>,
    ) -> Result<Tensor> {
        let b_sz = xs.dim(0)?;
        let mut hybrid_cache = self.cache.hybrid();
        let trail = hybrid_cache.records_trail(xs.dim(1)?);
        let state_indices = hybrid_cache.state_indices().cloned();
        let state_indices_host: Option<Vec<u32>> =
            hybrid_cache.state_indices_host().map(|s| s.to_vec());
        if self
            .layer_types
            .iter()
            .any(|lt| matches!(lt, LayerType::LinearAttention))
            && state_indices.is_none()
        {
            hanzo_ml::bail!(
                "Hybrid recurrent state indices are required for linear-attention layers."
            );
        }

        // Compute MRoPE cos/sin using first full-attention layer's rotary embedding
        let cos_sin = {
            let first_attn_idx = self
                .layer_types
                .iter()
                .position(|lt| *lt == LayerType::FullAttention)
                .expect("No full attention layer found");
            match &self.layers[first_attn_idx].layer_impl {
                LayerImpl::FullAttention(attn) => {
                    attn.rotary_emb.compute_cos_sin(position_ids, xs.dtype())?
                }
                _ => unreachable!(),
            }
        };

        let attention_mask = DeviceMappedMask::new(attention_mask.clone(), &*self.mapper)?;

        // Precompute deepstack index tensors once to avoid repeated CPU-GPU syncs
        let deepstack_indices = if let Some(visual_pos_masks) = visual_pos_masks {
            let mask_flat: Vec<f32> = visual_pos_masks
                .to_device(&self.device)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1()?;
            let indices: Vec<u32> = mask_flat
                .iter()
                .enumerate()
                .filter(|(_, &v)| v > 0.0)
                .map(|(i, _)| i as u32)
                .collect();
            if indices.is_empty() {
                None
            } else {
                let hidden = xs.dim(hanzo_ml::D::Minus1)?;
                let n = indices.len();
                let idx = Tensor::from_vec(indices, (n,), &self.device)?;
                let idx_expanded = idx.unsqueeze(1)?.repeat((1, hidden))?;
                Some((idx, idx_expanded))
            }
        } else {
            None
        };

        let capture_layers = self.spec_capture.layers_for(seqlen_offsets.len());
        let mut captured: Vec<Tensor> = Vec::with_capacity(capture_layers.len());
        // The paged cache holds one K/V pair per attention layer, so an attention layer reads it
        // at its ordinal among attention layers, not at its decoder index.
        let mut kv_layer = 0;
        for (i, layer) in self.layers.iter().enumerate() {
            xs = self.mapper.map(xs, i)?;

            match &self.layer_types[i] {
                LayerType::FullAttention => {
                    if let Some(HybridLayerCache::Attention(kv_cache)) = hybrid_cache.get_mut(i) {
                        xs = layer.forward_attention(
                            &xs,
                            &attention_mask.get(xs.device()),
                            &cos_sin,
                            kv_cache,
                            ctx.paged_layer(kv_layer),
                            ctx.flash_params(),
                        )?;
                    }
                    kv_layer += 1;
                }
                LayerType::LinearAttention => {
                    if let Some(HybridLayerCache::Recurrent(pool)) = hybrid_cache.get_mut(i) {
                        if b_sz == 1 {
                            if let Some(slot) =
                                state_indices_host.as_ref().and_then(|s| s.first().copied())
                            {
                                let slots = PoolSlots::One {
                                    slot: slot as usize,
                                    offset: seqlen_offsets.first().copied().unwrap_or(0),
                                };
                                xs = forward_pooled(pool, slots, i, trail, |cache| {
                                    layer.forward_linear(&xs, cache)
                                })?;
                            } else {
                                let slots = PoolSlots::many(
                                    state_indices.as_ref(),
                                    state_indices_host.as_deref(),
                                )?;
                                xs = forward_pooled(pool, slots, i, trail, |cache| {
                                    layer.forward_linear(&xs, cache)
                                })?;
                            }
                        } else {
                            let slots = PoolSlots::many(
                                state_indices.as_ref(),
                                state_indices_host.as_deref(),
                            )?;
                            xs = forward_pooled(pool, slots, i, trail, |cache| {
                                layer.forward_linear(&xs, cache)
                            })?;
                        }
                    } else {
                        hanzo_ml::bail!(
                            "Hybrid cache layer {i} is not recurrent for a linear-attention layer."
                        );
                    }
                }
            }

            // Integrate DeepStack visual features when provided
            if let (Some((idx, idx_expanded)), Some(deepstack)) =
                (&deepstack_indices, deepstack_visual_embeds)
            {
                if i < deepstack.len() {
                    xs = self.deepstack_process(xs, idx, idx_expanded, &deepstack[i])?;
                }
            }
            if capture_layers.contains(&i) {
                captured.push(xs.clone());
            }
        }
        if !capture_layers.is_empty() {
            let start_pos = seqlen_offsets.first().copied().unwrap_or(0);
            self.spec_capture.fold(start_pos, captured)?;
        }
        let xs = xs.to_device(&self.device)?;
        let xs = xs.apply(&self.norm)?;
        let xs = ctx.logits(&xs)?;
        if self.store_spec.load(Ordering::Relaxed) {
            // The same row selection the logits get, so a row index means the same position in both.
            let positions = ctx.logits(&position_ids.permute((1, 2, 0))?.contiguous()?)?;
            if let Ok(mut slot) = self.last_spec.lock() {
                *slot = Some(SpecCapture {
                    hidden: xs.clone(),
                    positions,
                });
            }
        }
        self.lm_head.forward(&xs)
    }

    /// Stash the final-norm hidden state and positions of each forward for the MTP head.
    pub(super) fn set_store_spec(&self, store: bool) {
        self.store_spec.store(store, Ordering::Relaxed);
        if !store {
            if let Ok(mut slot) = self.last_spec.lock() {
                *slot = None;
            }
        }
    }

    /// What the last forward stashed, if any.
    pub(super) fn last_spec(&self) -> Option<SpecCapture> {
        self.last_spec.lock().ok().and_then(|slot| slot.clone())
    }

    pub(super) fn mapper(&self) -> &dyn DeviceMapper {
        &*self.mapper
    }

    /// The embedding and output head, lent to a draft that carries neither.
    pub(super) fn shared_heads(&self) -> crate::speculative::SpeculativeSharedHeads {
        let embed_tokens = self.embed_tokens.clone();
        let dtype = self.dtype;
        let lm_head = Arc::clone(&self.lm_head);
        crate::speculative::SpeculativeSharedHeads {
            embed: Arc::new(move |ids: &Tensor| embed_tokens.forward(ids, dtype)),
            lm_head: Arc::new(move |hidden: &Tensor| lm_head.forward(hidden)),
        }
    }

    fn deepstack_process(
        &self,
        hidden_states: Tensor,
        idx: &Tensor,
        idx_expanded: &Tensor,
        visual_embeds: &Tensor,
    ) -> Result<Tensor> {
        let device = hidden_states.device();
        let dtype = hidden_states.dtype();
        let visual_embeds = visual_embeds.to_device(device)?.to_dtype(dtype)?;

        let (batch, seq, hidden) = hidden_states.dims3()?;
        let total = batch * seq;
        let hidden_flat = hidden_states.reshape((total, hidden))?;

        if idx.dim(0)? != visual_embeds.dim(0)? {
            hanzo_ml::bail!(
                "Mismatch between DeepStack visual embeds ({}) and mask positions ({})",
                visual_embeds.dim(0)?,
                idx.dim(0)?
            );
        }

        let result = hidden_flat.scatter_add(idx_expanded, &visual_embeds, 0)?;
        result.reshape((batch, seq, hidden))
    }
}

impl IsqModel for Qwen3_5TextModel {
    fn get_layers(
        &mut self,
    ) -> (
        Vec<(&mut Arc<dyn QuantMethod>, Option<usize>)>,
        &dyn DeviceMapper,
    ) {
        let mut tensors = Vec::new();
        tensors.push((&mut self.lm_head, None));
        for (i, layer) in self.layers.iter_mut().enumerate() {
            match &mut layer.layer_impl {
                LayerImpl::FullAttention(attn) => {
                    tensors.push((&mut attn.q_proj, Some(i)));
                    tensors.push((&mut attn.k_proj, Some(i)));
                    tensors.push((&mut attn.v_proj, Some(i)));
                    tensors.push((&mut attn.o_proj, Some(i)));
                }
                LayerImpl::LinearAttention(gdn) => {
                    tensors.push((&mut gdn.out_proj, Some(i)));
                }
            }
            for l in layer.mlp.get_isq_layers() {
                tensors.push((l, Some(i)));
            }
        }
        (tensors, &*self.mapper)
    }

    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        let uvb_lm = uvb.pp("model").pp("language_model");
        match &self.embed_tokens {
            TextEmbedding::Dense(emb) => {
                uvb_lm.pp("embed_tokens").add(emb);
            }
            TextEmbedding::Afq(afq) => {
                if let Ok(w) = afq.dequantize_w() {
                    uvb_lm.pp("embed_tokens").add_tensor("weight", w);
                }
            }
        }
        uvb_lm.pp("norm").add(&self.norm);

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let uvb_l = uvb_lm.pp("layers").pp(layer_idx);
            uvb_l.pp("input_layernorm").add(&layer.input_layernorm);
            uvb_l
                .pp("post_attention_layernorm")
                .add(&layer.post_attention_layernorm);

            match &layer.layer_impl {
                LayerImpl::FullAttention(attn) => {
                    uvb_l.pp("self_attn").pp("q_norm").add(&attn.q_norm);
                    uvb_l.pp("self_attn").pp("k_norm").add(&attn.k_norm);
                }
                LayerImpl::LinearAttention(gdn) => {
                    gdn.add_residual_tensors(&uvb_l.pp("linear_attn"));
                }
            }
        }

        uvb.to_safetensors()
    }
}
