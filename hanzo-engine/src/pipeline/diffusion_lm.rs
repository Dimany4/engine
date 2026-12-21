use std::any::Any;
use std::collections::{HashMap, VecDeque};
use std::str::FromStr;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::Result;
use hanzo_ml::{Device, Tensor};
use hanzo_quant::IsqType;
use hf_hub::{api::sync::ApiBuilder, Repo, RepoType};
use indicatif::MultiProgress;
use rand_isaac::Isaac64Rng;
use std::path::PathBuf;
use tokenizers::Tokenizer;
use tokio::sync::Mutex;

use crate::lora::Ordering;
use crate::models::llada::{self, CacheMode, GenParams};
use crate::paged_attention::{KvCacheLayout, ModelConfigMetadata};
use crate::pipeline::chat_template::{calculate_eos_tokens, GenerationConfig};
use crate::pipeline::llg::build_llg_factory;
use crate::pipeline::sampling::finish_or_add_toks_to_seq;
use crate::pipeline::{
    get_chat_template, get_model_paths, get_xlora_paths, AnyMoePipelineMixin, Cache,
    CacheBackendMetadata, CacheManagerMixin, ChatTemplate, EitherCache, ForwardInputsResult,
    GeneralMetadata, IsqModel, IsqOrganization, IsqPipelineMixin, Loader, LocalModelPaths,
    MetadataMixin, Modalities, ModelCategory, ModelKind, ModelPaths, Pipeline, PreProcessingMixin,
    Processor, SupportedModality, TokenSource, UqffFullSer,
};
use crate::prefix_cacher::PrefixCacheManagerV2;
use crate::sampler::Logprobs;
use crate::sequence::{Sequence, SequenceState, StopReason};
use crate::utils::progress::new_multi_progress;
use crate::utils::tokenizer::get_tokenizer;
use crate::utils::tokens::get_token;
use crate::utils::varbuilder_utils::{from_mmaped_safetensors, DeviceForLoadTensor};
use crate::{get_paths, DeviceMapSetting, PagedAttentionConfig, TryIntoDType};

const DEFAULT_GEN_LENGTH: usize = 128;
const DEFAULT_BLOCK_LENGTH: usize = 32;
const DEFAULT_CONFIDENCE_THRESHOLD: f32 = 0.90;

fn parse_env_threshold() -> Option<f32> {
    let raw = std::env::var("HANZO_LLADA_THRESHOLD")
        .or_else(|_| std::env::var("LLADA_THRESHOLD"))
        .ok();
    match raw {
        None => Some(DEFAULT_CONFIDENCE_THRESHOLD),
        Some(s) => {
            let trimmed = s.trim().to_ascii_lowercase();
            if matches!(trimmed.as_str(), "0" | "0.0" | "none" | "off" | "false") {
                None
            } else {
                trimmed
                    .parse::<f32>()
                    .ok()
                    .filter(|&v| v > 0.0 && v <= 1.0)
                    .or(Some(DEFAULT_CONFIDENCE_THRESHOLD))
            }
        }
    }
}

fn parse_env_cache_mode() -> CacheMode {
    std::env::var("HANZO_LLADA_CACHE")
        .or_else(|_| std::env::var("LLADA_CACHE"))
        .ok()
        .and_then(|s| CacheMode::from_env_str(&s))
        .unwrap_or(CacheMode::Dual)
}

pub struct DiffusionLmPipeline {
    model: llada::Model,
    tokenizer: Arc<Tokenizer>,
    chat_template: Arc<ChatTemplate>,
    metadata: Arc<GeneralMetadata>,
    model_id: String,
    measured: Arc<crate::pipeline::Measured>,
    config_json: String,
    template_filename: Option<PathBuf>,
    generation_config: Option<PathBuf>,
    silent: bool,
    dummy_cache: EitherCache,
    // seq id -> remaining generated tokens (denoised on the prompt step, drained one per step).
    buffers: HashMap<usize, VecDeque<u32>>,
}

pub struct DiffusionLmLoader {
    pub model_id: String,
    pub tokenizer_json: Option<String>,
    pub chat_template: Option<String>,
    pub xlora_model_id: Option<String>,
    pub lora_adapter_ids: Option<Vec<String>>,
    pub xlora_order: Option<Ordering>,
}

impl DiffusionLmLoader {
    pub fn new(model_id: String) -> Self {
        Self {
            model_id,
            tokenizer_json: None,
            chat_template: None,
            xlora_model_id: None,
            lora_adapter_ids: None,
            xlora_order: None,
        }
    }
}

impl Loader for DiffusionLmLoader {
    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    fn load_model_from_hf(
        &self,
        revision: Option<String>,
        token_source: TokenSource,
        dtype: &dyn TryIntoDType,
        device: &Device,
        silent: bool,
        mapper: DeviceMapSetting,
        in_situ_quant: Option<IsqType>,
        paged_attn_config: Option<PagedAttentionConfig>,
    ) -> Result<Arc<Mutex<dyn Pipeline + Send + Sync>>> {
        let paths: anyhow::Result<Box<dyn ModelPaths>> = get_paths!(
            LocalModelPaths,
            &token_source,
            revision.clone(),
            self,
            None,
            None,
            silent,
            false
        );
        self.load_model_from_path(
            &paths?,
            dtype,
            device,
            silent,
            mapper,
            in_situ_quant,
            paged_attn_config,
        )
    }

    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    fn load_model_from_path(
        &self,
        paths: &Box<dyn ModelPaths>,
        dtype: &dyn TryIntoDType,
        device: &Device,
        silent: bool,
        _mapper: DeviceMapSetting,
        in_situ_quant: Option<IsqType>,
        paged_attn_config: Option<PagedAttentionConfig>,
    ) -> Result<Arc<Mutex<dyn Pipeline + Send + Sync>>> {
        if paged_attn_config.is_some() {
            tracing::warn!(
                "PagedAttention is not supported for diffusion LMs (uses block-level Fast-dLLM KV cache); disabling."
            );
        }

        let measured =
            crate::pipeline::Measured::of(&**paths, &[], in_situ_quant, None, Default::default())?;
        let config_json = measured.config_text(paths.get_config_filename())?;
        let config: llada::Config = serde_json::from_str(&config_json)?;
        let dtype = dtype.try_into_dtype(&[device])?;
        measured.applied("dtype", &format!("{dtype:?}"));

        let vb = from_mmaped_safetensors(
            paths.get_weight_filenames().to_vec(),
            Vec::new(),
            Some(dtype),
            device,
            vec![None],
            silent,
            None,
            |_| true,
            Arc::new(|_| DeviceForLoadTensor::Base),
        )?;
        let multi_progress = Arc::new(MultiProgress::new());
        let mut model = llada::Model::new(&config, vb, device, &multi_progress)?;

        let tokenizer = get_tokenizer(paths.get_tokenizer_filename(), None)?;
        let gen_conf: Option<GenerationConfig> = paths.get_gen_conf_filename().map(|f| {
            serde_json::from_str(&hanzo_quant::pinned::read_to_string(f).unwrap()).unwrap()
        });
        let chat_template = get_chat_template(paths, None, None, None, None);
        let mut eos = calculate_eos_tokens(&chat_template, gen_conf.as_ref(), &tokenizer);
        if !eos.contains(&config.eos_token_id) {
            eos.push(config.eos_token_id);
        }
        if let Some(eot) = tokenizer.token_to_id("<|eot_id|>") {
            if !eos.contains(&eot) {
                eos.push(eot);
            }
        }
        let llg_factory = build_llg_factory(tokenizer.clone(), eos.first().copied())?;

        if let Some(isq_type) = in_situ_quant {
            let isq_progress = Arc::new(new_multi_progress());
            model.quantize(
                Some(isq_type),
                device.clone(),
                None,
                silent,
                None,
                IsqOrganization::Default,
                true,
                None,
                UqffFullSer {
                    tokenizer: &tokenizer,
                    template_filename: paths.get_template_filename(),
                    generation_config: paths.get_gen_conf_filename(),
                    config: config_json.clone(),
                    processor_filename: &None,
                    preprocessor_filename: &None,
                    modules: None,
                    module_paths: None,
                },
                isq_progress,
            )?;
        }

        let max_seq_len = model.max_seq_len();
        Ok(Arc::new(Mutex::new(DiffusionLmPipeline {
            model,
            tokenizer: tokenizer.into(),
            chat_template: Arc::new(chat_template),
            model_id: self.model_id.clone(),
            measured,
            config_json,
            template_filename: paths.get_template_filename().clone(),
            generation_config: paths.get_gen_conf_filename().cloned(),
            silent,
            dummy_cache: EitherCache::Full(Cache::new(0, false)),
            buffers: HashMap::new(),
            metadata: Arc::new(GeneralMetadata {
                max_seq_len,
                llg_factory: Some(llg_factory),
                is_xlora: false,
                no_prefix_cache: true,
                num_hidden_layers: config.n_layers,
                eos_tok: eos,
                kind: ModelKind::Normal,
                no_kv_cache: true,
                activation_dtype: dtype,
                sliding_window: None,
                cache_config: None,
                cache_engine: None,
                // Present only so the engine's Text-path cache-preallocation guard passes; the Full
                // cache leaves `needs_preallocated_cache` empty so nothing is actually allocated.
                model_metadata: Some(Arc::new(ModelConfigMetadata {
                    max_seq_len,
                    num_layers: config.n_layers,
                    hidden_size: config.d_model,
                    num_kv_heads: config.num_kv_heads(),
                    num_attn_heads: config.n_heads,
                    sliding_window: None,
                    k_head_dim: config.head_dim(),
                    v_head_dim: config.head_dim(),
                    kv_cache_layout: KvCacheLayout::Standard,
                })),
                modalities: Modalities {
                    input: vec![SupportedModality::Text],
                    output: vec![SupportedModality::Text],
                },
                qsa_sliding_capable: false,
            }),
        })))
    }

    fn get_id(&self) -> String {
        self.model_id.clone()
    }

    fn get_kind(&self) -> ModelKind {
        ModelKind::Normal
    }
}

impl DiffusionLmPipeline {
    // gen_length = requested completion (or default) rounded up to a block multiple and capped by the
    // remaining context; uses Fast-dLLM Dual KV-cache (default, overridable via HANZO_LLADA_CACHE /
    // LLADA_CACHE) + confidence-threshold parallel unmasking (default 0.90, overridable via
    // HANZO_LLADA_THRESHOLD / LLADA_THRESHOLD) and early EOS-block stop.
    fn gen_params_for(&self, seq: &Sequence) -> GenParams {
        let block = DEFAULT_BLOCK_LENGTH;
        let requested = seq.max_len().unwrap_or(DEFAULT_GEN_LENGTH).max(1);
        let room = self
            .metadata
            .max_seq_len
            .saturating_sub(seq.get_toks().len())
            .max(block);
        let gen = (requested.div_ceil(block) * block)
            .min(room / block * block)
            .max(block);
        #[allow(clippy::cast_possible_truncation)]
        let temperature = seq.sampler().temperature().unwrap_or(0.0) as f32;
        GenParams {
            gen_length: gen,
            steps: gen,
            block_length: block,
            cache_mode: parse_env_cache_mode(),
            confidence_threshold: parse_env_threshold(),
            stop_on_eos_block: true,
            eos_token_ids: self.metadata.eos_tok.clone(),
            temperature,
        }
    }
}

impl PreProcessingMixin for DiffusionLmPipeline {
    fn get_processor(&self) -> Arc<dyn Processor> {
        Arc::new(crate::pipeline::processing::BasicProcessor)
    }
    fn get_chat_template(&self) -> Option<Arc<ChatTemplate>> {
        Some(self.chat_template.clone())
    }
    fn get_input_processor_config(&self) -> Option<Arc<dyn Any>> {
        None
    }
}

impl IsqPipelineMixin for DiffusionLmPipeline {
    fn re_isq_model(&mut self, dtype: IsqType) -> Result<()> {
        self.measured.requantizing();
        let device = self.device();
        let multi_progress = Arc::new(new_multi_progress());
        self.model.quantize(
            Some(dtype),
            device,
            None,
            self.silent,
            None,
            IsqOrganization::Default,
            true,
            None,
            UqffFullSer {
                tokenizer: &self.tokenizer,
                template_filename: &self.template_filename,
                generation_config: self.generation_config.as_ref(),
                config: self.config_json.clone(),
                processor_filename: &None,
                preprocessor_filename: &None,
                modules: None,
                module_paths: None,
            },
            multi_progress,
        )?;
        self.measured.requantized(dtype);
        Ok(())
    }
}

impl CacheManagerMixin for DiffusionLmPipeline {
    fn clone_in_cache(&self, _seqs: &mut [&mut Sequence]) {}
    fn clone_out_cache(&self, _seqs: &mut [&mut Sequence]) {}
    fn set_none_cache(
        &self,
        _seqs: &mut [&mut Sequence],
        _reset_non_granular: bool,
        _modify_draft_cache: bool,
        _load_preallocated_cache: bool,
    ) {
    }
    fn cache(&self) -> &EitherCache {
        &self.dummy_cache
    }
}

impl MetadataMixin for DiffusionLmPipeline {
    fn device(&self) -> Device {
        self.model.device().clone()
    }
    fn get_metadata(&self) -> Arc<GeneralMetadata> {
        self.metadata.clone()
    }
    fn name(&self) -> String {
        self.model_id.clone()
    }
    fn measured(&self) -> Option<Arc<crate::pipeline::Measured>> {
        Some(self.measured.clone())
    }
    fn reset_non_granular_state(&self) {}
    fn tokenizer(&self) -> Option<Arc<Tokenizer>> {
        Some(self.tokenizer.clone())
    }
    fn device_mapper(&self) -> Option<&dyn crate::device_map::DeviceMapper> {
        None
    }
}

#[async_trait::async_trait]
impl Pipeline for DiffusionLmPipeline {
    fn forward_inputs(
        &mut self,
        _inputs: Box<dyn Any>,
        _return_raw_logits: bool,
    ) -> std::result::Result<ForwardInputsResult, hanzo_ml::Error> {
        hanzo_ml::bail!("DiffusionLmPipeline drives generation from `step`, not `forward_inputs`.")
    }

    // One denoise pass fills a per-sequence token buffer on the prompt step; each step emits the next
    // buffered token through the shared AR finalizer (streaming/stop/detokenization reused verbatim).
    async fn step(
        &mut self,
        input_seqs: &mut [&mut Sequence],
        is_prompt: bool,
        _return_raw_logits: bool,
        prefix_cacher: &mut PrefixCacheManagerV2,
        _disable_eos_stop: bool,
        _rng: Arc<std::sync::Mutex<Isaac64Rng>>,
        _backend_metadata: CacheBackendMetadata,
    ) -> std::result::Result<Duration, hanzo_ml::Error> {
        let eos = self.metadata.eos_tok.clone();
        let mut exec = Duration::ZERO;

        if is_prompt {
            for seq in input_seqs.iter() {
                let prompt = seq.get_toks().to_vec();
                let params = self.gen_params_for(seq);
                let start = Instant::now();
                let (toks, stats) = self.model.generate_with_stats(&prompt, &params)?;
                exec += start.elapsed();
                tracing::debug!(
                    seq_id = *seq.id(),
                    steps = stats.steps_executed,
                    max_steps = stats.max_steps,
                    tokens = stats.tokens_generated,
                    tokens_per_step = stats.tokens_per_step,
                    cache_mode = ?stats.cache_mode,
                    early_stopped = stats.early_stopped,
                    "DiffusionLmPipeline denoise pass complete"
                );
                self.buffers.insert(*seq.id(), toks.into());
            }
        }

        for seq in input_seqs.iter_mut() {
            let next = self.buffers.get_mut(seq.id()).and_then(|b| b.pop_front());
            match next {
                Some(token) => {
                    let logprobs = Logprobs {
                        token,
                        logprob: 0.0,
                        bytes: None,
                        top_logprobs: None,
                    };
                    finish_or_add_toks_to_seq(
                        &*self,
                        prefix_cacher,
                        seq,
                        logprobs,
                        Some(eos.as_slice()),
                        false,
                    )
                    .await?;
                }
                None => {
                    seq.set_state(SequenceState::Done(StopReason::Length(
                        self.metadata.max_seq_len,
                    )));
                }
            }
        }
        input_seqs
            .iter()
            .filter(|s| self.buffers.get(s.id()).is_some_and(VecDeque::is_empty))
            .map(|s| *s.id())
            .collect::<Vec<_>>()
            .into_iter()
            .for_each(|id| {
                self.buffers.remove(&id);
            });

        Ok(exec)
    }

    async fn sample_causal_gen(
        &self,
        _seqs: &mut [&mut Sequence],
        _logits: Vec<Tensor>,
        _prefix_cacher: &mut PrefixCacheManagerV2,
        _disable_eos_stop: bool,
        _rng: Arc<std::sync::Mutex<Isaac64Rng>>,
    ) -> std::result::Result<(), hanzo_ml::Error> {
        hanzo_ml::bail!("`sample_causal_gen` is not used by DiffusionLmPipeline.")
    }

    fn category(&self) -> ModelCategory {
        ModelCategory::Text
    }
}

impl AnyMoePipelineMixin for DiffusionLmPipeline {}
