use super::llg::build_llg_factory;
use super::{
    get_model_paths, get_xlora_paths, text_models_inputs_processor::ModelInputs, AdapterKind,
    CacheManager, GeneralMetadata, Loader, ModelKind, ModelPaths, PrettyName, QuantizationKind,
    TokenSource,
};
use super::{
    AnyMoePipelineMixin, CacheManagerMixin, EitherCache, ForwardInputsResult, IsqPipelineMixin,
    MetadataMixin, ModelCategory, PreProcessingMixin,
};
use crate::attention::ATTENTION_CHUNK_SIZE;
use crate::device_map::{self, DeviceMapper};
use crate::distributed::WorkerTransferData;
use crate::gguf::{
    get_gguf_chat_template, {convert_gguf_to_hf_tokenizer, GgufTokenizerConversion},
};
use crate::gguf::{Content, GGUFArchitecture};
use crate::kv_cache::{FullCacheManager, HybridCacheManager, NormalCacheManager};
use crate::lora::Ordering;
use crate::paged_attention::{
    calculate_cache_config, AttentionImplementation, CacheEngine, ModelConfigLike,
};
use crate::pipeline::chat_template::{calculate_eos_tokens, BeginEndUnkPadTok, GenerationConfig};
#[cfg(feature = "cuda")]
use crate::pipeline::cuda_graph::{
    capture_cuda_graph_with_output, cuda_decode_graphs_enabled, cuda_prefill_graphs_enabled,
    zen6_cuda_decode_graphs_enabled, CudaDecodeGraphKey, CudaDecodeGraphMetadataBuffers,
    CudaGraphHandle, CUDA_DECODE_GRAPH_CACHE_CAPACITY,
};
use crate::pipeline::loaders::DeviceMappedModelLoader;
#[cfg(feature = "rocm")]
use crate::pipeline::rocm_graph::{
    rocm_decode_graphs_enabled, zen6_rocm_decode_graphs_enabled, RocmDecodeGraphKey,
    RocmDecodeGraphMetadataBuffers, RocmGraphHandle, ROCM_DECODE_GRAPH_CACHE_CAPACITY,
};
use crate::pipeline::sampling::sample_and_add_toks;
#[cfg(any(feature = "cuda", feature = "rocm"))]
use crate::pipeline::text_models_inputs_processor::{FlashParams, PagedAttentionInputMetadata};
use crate::pipeline::ChatTemplate;
use crate::pipeline::{get_chat_template, Modalities, SupportedModality};
use crate::pipeline_parallel::{pp_worker_step, use_pipeline_parallel};
use crate::prefix_cacher::PrefixCacheManagerV2;
use crate::sequence::Sequence;
use crate::utils::gguf_metadata::{ContentConfig, GgufDeviceMapLoaderInner};
use crate::utils::model_config as ModelConfig;
use crate::utils::progress::ProgressScopeGuard;
use crate::utils::tokenizer::get_tokenizer;
use crate::xlora_models::NonGranularState;
use crate::{
    distributed, get_mut_arcmutex, get_paths_gguf, DeviceMapSetting, LocalModelPaths,
    PagedAttentionConfig, Pipeline, Topology, TryIntoDType,
};
use crate::{
    models::quantized_deepseek2::ModelWeights as QDeepSeek2,
    models::quantized_deepseek4::ModelWeights as QDeepSeek4,
    models::quantized_gemma::ModelWeights as QGemma,
    models::quantized_glm4_moe::ModelWeights as QGlm4Moe,
    models::quantized_gptoss::ModelWeights as QGptOss,
    models::quantized_llama::ModelWeights as QLlama,
    models::quantized_minimax::ModelWeights as QMiniMax,
    models::quantized_phi2::ModelWeights as QPhi,
    models::quantized_phi3::ModelWeights as QPhi3,
    models::quantized_qwen::ModelWeights as QQwen,
    models::quantized_qwen3::ModelWeights as QQwen3,
    models::quantized_qwen3_5_moe::ModelWeights as QQwen35,
    models::quantized_qwen3_moe::ModelWeights as QQwen3MoE,
    models::quantized_qwen3_next::ModelWeights as QQwen3Next,
    models::quantized_starcoder2::ModelWeights as QStarcoder2,
    models::quantized_zen6::ModelWeights as QZen6,
    utils::tokens::get_token,
    xlora_models::{XLoraQLlama, XLoraQPhi3},
};
use anyhow::{bail, Result};
use either::Either;
#[cfg(any(feature = "cuda", feature = "rocm", feature = "vulkan"))]
use hanzo_ml::Var;
use hanzo_ml::{Device, Tensor};
use hanzo_quant::IsqType;
use hf_hub::{api::sync::ApiBuilder, Repo, RepoType};
use rand_isaac::Isaac64Rng;
use std::any::Any;
use std::env;
use std::path::PathBuf;
use std::str::FromStr;
use std::sync::Arc;
use tokenizers::Tokenizer;
use tokio::sync::Mutex;
use tracing::{debug, info, warn};

enum Model {
    Llama(QLlama),
    Phi2(QPhi),
    XLoraLlama(XLoraQLlama),
    XLoraPhi3(XLoraQPhi3),
    Phi3(QPhi3),
    Gemma(QGemma),
    MiniMax(QMiniMax),
    Starcoder2(QStarcoder2),
    Qwen(QQwen),
    Qwen3(QQwen3),
    Qwen3MoE(QQwen3MoE),
    Qwen3Next(QQwen3Next),
    Qwen35(QQwen35),
    Zen6(QZen6),
    Deepseek2(QDeepSeek2),
    Deepseek4(QDeepSeek4),
    GptOss(QGptOss),
    Glm4Moe(QGlm4Moe),
}

impl Model {
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    fn variant_name(&self) -> &'static str {
        match self {
            Model::Llama(_) => "Llama",
            Model::Phi2(_) => "Phi2",
            Model::XLoraLlama(_) => "XLoraLlama",
            Model::XLoraPhi3(_) => "XLoraPhi3",
            Model::Phi3(_) => "Phi3",
            Model::Gemma(_) => "Gemma",
            Model::MiniMax(_) => "MiniMax",
            Model::Starcoder2(_) => "Starcoder2",
            Model::Qwen(_) => "Qwen",
            Model::Qwen3(_) => "Qwen3",
            Model::Qwen3MoE(_) => "Qwen3MoE",
            Model::Qwen3Next(_) => "Qwen3Next",
            Model::Qwen35(_) => "Qwen35",
            Model::Zen6(_) => "Zen6",
            Model::Deepseek2(_) => "Deepseek2",
            Model::Deepseek4(_) => "Deepseek4",
            Model::GptOss(_) => "GptOss",
            Model::Glm4Moe(_) => "Glm4Moe",
        }
    }

    #[cfg(any(feature = "cuda", feature = "rocm"))]
    fn variant_supports_decode_graph_static(&self) -> bool {
        #[cfg(feature = "cuda")]
        let zen6_enabled = zen6_cuda_decode_graphs_enabled();
        #[cfg(all(not(feature = "cuda"), feature = "rocm"))]
        let zen6_enabled = zen6_rocm_decode_graphs_enabled();
        match self {
            Model::Llama(model) => model.supports_decode_graph(),
            model => gguf_graph_eligible_variant_with_zen6(model.variant_name(), zen6_enabled),
        }
    }

    #[cfg(any(feature = "cuda", feature = "rocm"))]
    fn graph_single_seq_only(&self) -> bool {
        #[cfg(feature = "cuda")]
        {
            matches!(
                self,
                Model::Qwen35(_) | Model::Qwen3MoE(_) | Model::Deepseek2(_)
            )
        }
        #[cfg(all(not(feature = "cuda"), feature = "rocm"))]
        {
            matches!(
                self,
                Model::Qwen35(_) | Model::Qwen3MoE(_) | Model::Deepseek2(_)
            )
        }
    }

    #[cfg(any(feature = "cuda", feature = "rocm"))]
    fn active_recurrent_state_indices(&self) -> Option<Tensor> {
        match self {
            Model::Zen6(model) => model.active_recurrent_state_indices(),
            _ => None,
        }
    }

    #[cfg(any(feature = "cuda", feature = "rocm"))]
    fn active_recurrent_slot(&self) -> Option<usize> {
        match self {
            Model::Zen6(model) => model.active_recurrent_slot(),
            Model::Qwen35(model) => model
                .cache
                .hybrid()
                .state_indices_host()
                .and_then(|s| s.first().copied())
                .map(|s| s as usize),
            _ => None,
        }
    }

    #[cfg(any(feature = "cuda", feature = "rocm"))]
    fn recurrent_pool_generation(&self) -> u64 {
        match self {
            Model::Zen6(model) => model.recurrent_pool_generation(),
            Model::Qwen35(model) => model.cache.hybrid().recurrent_pool_generation(),
            _ => 0,
        }
    }

    #[cfg(any(feature = "cuda", feature = "rocm"))]
    #[allow(dead_code)]
    fn overlay_rev(&self) -> u32 {
        match self {
            Model::Zen6(model) => model.overlay_rev(),
            _ => 0,
        }
    }

    #[cfg(any(feature = "cuda", feature = "rocm"))]
    fn advance_hybrid_seqlen_offset(&self, seqlen_offsets: &[usize], passes: usize) {
        match self {
            Model::Zen6(model) => model.advance_hybrid_seqlen_offset(seqlen_offsets, passes),
            Model::Qwen35(model) => {
                let [offset] = *seqlen_offsets else {
                    return;
                };
                let mut hybrid = model.cache.hybrid();
                let Some(slot) = hybrid
                    .state_indices_host()
                    .and_then(|s| s.first().copied())
                    .map(|s| s as usize)
                else {
                    return;
                };
                for layer in &mut hybrid.caches {
                    if let crate::kv_cache::HybridLayerCache::Recurrent(pool) = layer {
                        pool.set_seqlen_offset(slot, offset + 1);
                    }
                }
            }
            _ => {}
        }
    }

    /// The model's self-speculative capability, if it carries an MTP head. This is
    /// the ONE place the enum maps a variant to [`SelfSpeculative`]; the speculative
    /// pipeline asks for the trait object and never matches on the architecture.
    /// Adding a self-speculative model = one arm here + the trait impl by its
    /// weights (e.g. GLM-5.2's in-band `nextn` head).
    ///
    /// [`SelfSpeculative`]: crate::speculative::SelfSpeculative
    fn as_self_speculative(&self) -> Option<&dyn crate::speculative::SelfSpeculative> {
        match self {
            // GLM-5.2 (`glm-dsa`) loads as Deepseek2 and carries an in-band `nextn` MTP head.
            Model::Deepseek2(m) => Some(m),
            Model::Deepseek4(m) => Some(m),
            // Qwen3.5 carries its head as the block trailing the transformer.
            Model::Qwen35(m) => Some(m),
            // Qwen3.8-Flash-Next's head ships as a GGUF of its own.
            Model::Zen6(m) => Some(m),
            _ => None,
        }
    }
}

/// Single-source graph eligibility by runtime model variant (not GGUF filename).
/// Qwen/Qwen3 use stable position buffers for paged decode. Qwen35, Zen6, and MoE
/// variants have additional single-sequence constraints (and Zen6 refreshes its
/// precomputed PLE n-gram embedding in place while running QSA group-closing and
/// post-budget sparse steps eagerly). Deepseek2's paged materialized-MLA path is
/// stable. Deepseek4 stays excluded because graph capture currently regresses its
/// kernel-bound decode. Llama has a separate runtime-specific support test.
/// `Model::Zen6` is default-on for CUDA decode graphs (`ENGINE_ZEN6_CUDA_GRAPHS=0` opts out)
/// with staged PLE n-gram `Var`, QSA boundary guard, recurrent-slot and recurrence-pass keying,
/// and FP8 KV warmup deferral.
#[allow(dead_code)]
fn gguf_graph_eligible_variant_with_zen6(name: &str, zen6_enabled: bool) -> bool {
    matches!(name, "Qwen" | "Qwen3" | "Qwen3MoE" | "Qwen35" | "Deepseek2")
        || (zen6_enabled && name == "Zen6")
}

#[allow(dead_code)]
fn gguf_graph_eligible_variant(name: &str) -> bool {
    gguf_graph_eligible_variant_with_zen6(name, true)
}

#[cfg(test)]
mod gguf_decode_graph_eligibility_tests {
    use super::{gguf_graph_eligible_variant, gguf_graph_eligible_variant_with_zen6};
    #[test]
    fn zen6_gguf_decode_graph_eligibility_default_on_with_opt_out() {
        assert!(gguf_graph_eligible_variant("Zen6"));
        assert!(gguf_graph_eligible_variant_with_zen6("Zen6", true));
        assert!(!gguf_graph_eligible_variant_with_zen6("Zen6", false));
        assert!(gguf_graph_eligible_variant("Qwen35"));
        assert!(gguf_graph_eligible_variant("Qwen3"));
        assert!(!gguf_graph_eligible_variant("Qwen3Next"));
    }
}

pub struct GGUFPipeline {
    model: Model,
    tokenizer: Arc<Tokenizer>,
    no_kv_cache: bool,
    chat_template: Arc<ChatTemplate>,
    model_id: String,
    measured: Arc<crate::pipeline::Measured>,
    non_granular_state: Option<NonGranularState>,
    metadata: Arc<GeneralMetadata>,
    generation_defaults: Option<crate::ModelGenerationDefaults>,
    mapper: Box<dyn DeviceMapper + Send + Sync>,
    draft_proposer: Option<Box<dyn crate::speculative::SpeculativeProposer + Send + Sync>>,
    /// The speculative proposer attached at load.
    drafter: Option<crate::speculative::SpeculativeAttachInfo>,
    /// The GGUF files this model was read from, so `--mtp-model self` finds a head inside one.
    weight_files: Vec<PathBuf>,
    /// Captured ROCm/HIP decode graphs, keyed by decode bucket. See
    /// [`crate::pipeline::rocm_graph`]. Mirrors `NormalPipeline::cuda_decode_graph`.
    #[cfg(feature = "rocm")]
    rocm_decode_graph: std::sync::Mutex<RocmDecodeGraphState>,
    /// Captured CUDA decode graphs, keyed by decode bucket. The GGUF analog of
    /// `NormalPipeline::cuda_decode_graph` (which only wires the safetensors path);
    /// reuses the same `cuda_graph` machinery for the quantized decode forward.
    #[cfg(feature = "cuda")]
    cuda_decode_graph: std::sync::Mutex<CudaDecodeGraphState>,
    #[cfg(feature = "cuda")]
    cuda_prefill_graph: std::sync::Mutex<CudaPrefillGraphState>,
    /// Captured Vulkan decode command-graph (single-token, naive KV cache). One graph at a time,
    /// invalidated on a KV-cache capacity grow. See [`crate::perf_flags::vulkan_graphs_enabled`].
    #[cfg(feature = "vulkan")]
    vulkan_decode_graph: std::sync::Mutex<VulkanDecodeGraphState>,
    forward_telemetry: crate::pipeline::AtomicForwardStepTelemetry,
}

#[cfg(feature = "rocm")]
#[derive(Default)]
struct RocmDecodeGraphState {
    entries: Vec<RocmDecodeGraphEntry>,
    denied: Vec<RocmDecodeGraphKey>,
    disabled: bool,
    captures: u64,
    replays: u64,
    evictions: u64,
    eager_steps: u64,
}

#[cfg(feature = "rocm")]
struct RocmDecodeGraphEntry {
    key: RocmDecodeGraphKey,
    graph: RocmGraphHandle,
    /// Stable input-ids buffer the captured `tok_embeddings` reads; refreshed in
    /// place each replay.
    input_ids: Var,
    /// Stable PLE n-gram embedding buffer for `Model::Zen6`; refreshed in place each replay.
    ngram_embed: Option<Var>,
    metadata_buffers: RocmDecodeGraphMetadataBuffers,
    /// Owns the rebound metadata referencing the stable device buffers so the
    /// cached tensors outlive the entry (mirrors the CUDA `_metadata` field).
    _metadata: PagedAttentionInputMetadata,
    /// RAII pins for any SwitchLinear adapter / CompressedDeltaBundle baked into this graph.
    _personalization_pin: crate::models::zen7_adapters::Zen7PersonalizationPin,
    /// The warmup logits tensor. Because the graph writes its output into this
    /// tensor's (stable) storage every replay, cloning it after a launch yields
    /// the current token's logits.
    logits: Tensor,
}

#[cfg(feature = "vulkan")]
#[derive(Default)]
struct VulkanDecodeGraphState {
    entry: Option<VulkanDecodeGraphEntry>,
    /// Graphs retired by a sequence switch, awaiting teardown. Destroying a graph frees its recorded
    /// command buffer and returns its pooled intermediates -- lock-contending work that would
    /// otherwise land on the NEXT sequence's first tokens, no matter which thread ran it. Parked
    /// entries are drained at the next capture instead: a point that is already expensive, already
    /// mid-sustained-generation, and never a first token. Bounded by [`Self::park`].
    retired: Vec<VulkanDecodeGraphEntry>,
    disabled: bool,
    /// The self-shaping capture policy: it observes generation lengths and decides when a capture
    /// will pay off for THIS workload (see [`GraphCapturePolicy`]).
    policy: GraphCapturePolicy,
}

#[cfg(feature = "vulkan")]
impl VulkanDecodeGraphState {
    /// Park a retired graph for deferred teardown, keeping at most two parked (the pinned pool
    /// intermediates of a parked graph are roughly one forward's transients; two is the natural
    /// worst case of switch-park-switch before any capture drains). Overflow falls back to dropping
    /// the oldest here -- rare, and no worse than the undeferred behavior.
    fn park(&mut self, entry: VulkanDecodeGraphEntry) {
        self.retired.push(entry);
        if self.retired.len() > 2 {
            self.retired.remove(0);
        }
    }
}

/// Replayed decode tokens a capture must run to repay its cost. A capture records the whole decode
/// dispatch stream once and pins its working set; it runs NO extra GPU work (the eager warmup forward
/// that precedes it is the token's real forward), so the cost is one command-buffer record, which each
/// subsequent replay recovers by skipping the per-token re-record + submit. Recording repays within a
/// couple of replayed tokens; this small margin exists only so a capture is never paid for a generation
/// too short to reuse it. The policy below decides *whether* a given workload reaches it.
#[cfg(feature = "vulkan")]
const VULKAN_GRAPH_BREAKEVEN: usize = 4;

/// Self-shaping decode-graph capture policy. A capture is worth recording only if it will be replayed
/// past [`VULKAN_GRAPH_BREAKEVEN`] tokens, and whether a generation runs that long is a property of
/// the LIVE workload, not a constant: a server answering in a handful of tokens should never capture,
/// one streaming long completions should capture as soon as it has banked the breakeven. So the policy
/// carries no hand-tuned threshold -- it observes completed generation lengths (an exponential moving
/// average) and arms capture only while the typical generation is long enough to profit. The same
/// build is then optimal for chat, batch summarization, and code generation with nothing to tune, and
/// the mechanism is backend-agnostic (the CUDA/ROCm decode graphs can adopt the same policy).
#[cfg(feature = "vulkan")]
#[derive(Debug)]
struct GraphCapturePolicy {
    /// EMA of completed decode-generation lengths (tokens) -- the workload-shape signal.
    ema_len: f64,
    /// Consecutive decode steps in the current sequence (eager or replayed).
    run: usize,
    /// The position the run expects next; any other position begins a new sequence.
    next_position: usize,
}

#[cfg(feature = "vulkan")]
impl Default for GraphCapturePolicy {
    fn default() -> Self {
        // Seed the EMA above the arming threshold (2× breakeven, see `capture_after`) so a fresh server
        // captures on its first sustained generation AND a short startup/warmup sequence cannot fold the
        // average below the threshold before any real generation is observed (seeding exactly at the
        // threshold let one 2-token warmup disarm capture). Matches the default-on intent.
        Self {
            ema_len: 4.0 * VULKAN_GRAPH_BREAKEVEN as f64,
            run: 0,
            next_position: 0,
        }
    }
}

#[cfg(feature = "vulkan")]
impl GraphCapturePolicy {
    /// Fold a finished sequence's length into the workload EMA.
    fn end_run(&mut self) {
        if self.run > 0 {
            // Light smoothing: react to a workload shift within a handful of generations without
            // letting one outlier flip the policy.
            const ALPHA: f64 = 0.2;
            self.ema_len = ALPHA * self.run as f64 + (1.0 - ALPHA) * self.ema_len;
            self.run = 0;
        }
    }

    /// Count one decode step at `position`, returning the resulting run length. A position that is not
    /// the expected next one closes the previous sequence (folding it into the EMA) and starts a new
    /// run -- so ONE call per decode step keeps both the run length and the workload signal current,
    /// whichever path (eager or replay) produced the token.
    fn tick(&mut self, position: usize) -> usize {
        if position != self.next_position {
            self.end_run();
        }
        self.run += 1;
        self.next_position = position + 1;
        self.run
    }

    /// The run length at which capturing becomes worthwhile for the observed workload, or `None` to
    /// suppress capture entirely. Capturing spends `breakeven` tokens eager and then repays only over
    /// the *replayed* tail, so a capture at `run = breakeven` profits only if the generation runs to
    /// about `2 × breakeven` (breakeven eager + breakeven replayed). Arm only when the typical
    /// generation is at least that long; when armed, capture at the breakeven to bank the longest tail.
    fn capture_after(&self) -> Option<usize> {
        (self.ema_len >= 2.0 * VULKAN_GRAPH_BREAKEVEN as f64).then_some(VULKAN_GRAPH_BREAKEVEN)
    }
}

#[cfg(all(test, feature = "vulkan"))]
mod graph_capture_policy {
    use super::{GraphCapturePolicy, VULKAN_GRAPH_BREAKEVEN};

    /// A fresh policy is armed: a server with no observed workload captures on its first sustained
    /// generation (the default-on intent).
    #[test]
    fn fresh_policy_arms() {
        assert_eq!(
            GraphCapturePolicy::default().capture_after(),
            Some(VULKAN_GRAPH_BREAKEVEN)
        );
    }

    /// A single short startup/warmup sequence must NOT disarm capture. Seeding the EMA exactly at the
    /// arming threshold let one 2-token warmup fold it below and suppress capture for the whole run; the
    /// seed sits above the threshold so a startup sequence cannot disarm a fresh server.
    #[test]
    fn short_warmup_does_not_disarm() {
        let mut p = GraphCapturePolicy::default();
        // A 2-token startup sequence, then a real generation begins at a discontinuous position (which
        // folds the finished 2-token run into the workload EMA).
        p.tick(0);
        p.tick(1);
        p.tick(1000);
        assert!(
            p.capture_after().is_some(),
            "a single short warmup sequence disarmed capture"
        );
    }

    /// A workload of consistently short generations DOES back off: the EMA settles below the arming
    /// threshold so a capture is never paid for generations too short to reuse it.
    #[test]
    fn sustained_short_workload_backs_off() {
        let mut p = GraphCapturePolicy::default();
        for seq in 0..50 {
            let base = seq * 1000;
            p.tick(base);
            p.tick(base + 1);
        }
        assert!(
            p.capture_after().is_none(),
            "a sustained short-generation workload should stop capturing"
        );
    }
}

#[cfg(feature = "vulkan")]
struct VulkanDecodeGraphEntry {
    /// The captured decode forward; `replay()` re-submits it in one queue submit + fence wait,
    /// replacing the eager per-token re-record of ~1.7k dispatches.
    graph: hanzo_ml::VkGraph,
    /// Shared per-forward attention buffers (scale + meta). One serves every layer; `seq_k` (the
    /// attended span) advances in place per replay via [`hanzo_ml::VkGraphAttn::set_seq_k`].
    attn: hanzo_ml::VkGraphAttn,
    /// Stable input-token buffer the captured embedding gather reads; refreshed each replay.
    input_ids: Var,
    /// Stable u32 position buffer feeding BOTH the captured RoPE and the device-offset KV append
    /// (the advancing write slot). Refreshed each replay; the two uses share one value (the position).
    positions: Var,
    /// The pinned logits tensor the captured output head writes; cloned after each replay for sampling.
    logits: Tensor,
    /// KV cache capacity the graph was captured against. The graph is invalidated (recaptured) once
    /// the write slot reaches this, since a cache grow reallocates the buffer whose handle the graph
    /// baked into its recorded descriptors.
    capacity: usize,
    /// The one decode position this graph is valid to replay next. A captured graph replays only a
    /// STRICTLY sequential continuation of the sequence it captured (position advances by exactly one
    /// per token, on the same KV buffers); any other position means a different / reset sequence, so
    /// the graph is invalidated and recaptured. Guards against replaying against another sequence's
    /// state (the naive cache is reallocated per sequence, unlike a persistent paged pool).
    next_position: usize,
}

#[cfg(feature = "cuda")]
#[derive(Default)]
struct CudaDecodeGraphState {
    entries: Vec<CudaDecodeGraphEntry>,
    disabled: bool,
    /// Keys whose multi-pass capture failed; they decode eagerly while everything else keeps
    /// its graph.
    denied: Vec<CudaDecodeGraphKey>,
    captures: u64,
    replays: u64,
    evictions: u64,
    eager_steps: u64,
}

#[cfg(feature = "cuda")]
struct CudaDecodeGraphEntry {
    key: CudaDecodeGraphKey,
    graph: CudaGraphHandle,
    input_ids: Var,
    /// Stable device buffer for single-token Zen6 PLE n-gram rows, refreshed on host
    /// before `graph.launch()` so `Model::Zen6` performs zero `DtoH` syncs under capture.
    ngram_embed: Option<Var>,
    metadata_buffers: CudaDecodeGraphMetadataBuffers,
    _metadata: PagedAttentionInputMetadata,
    _personalization_pin: crate::models::zen7_adapters::Zen7PersonalizationPin,
    logits: Tensor,
}

#[cfg(feature = "cuda")]
#[derive(Default)]
struct CudaPrefillGraphState {
    entries: Vec<CudaPrefillGraphEntry>,
    disabled: bool,
    // Shapes whose captured graph did not replay bit-exactly against the eager warmup: those buckets
    // stay eager forever (fail-closed) so the default-on path only ever serves verified-exact graphs.
    denied: Vec<CudaDecodeGraphKey>,
}

// Bitwise eager-vs-replay comparison of the prefill logits, computed once per captured shape. A
// graph is only trusted (cached for replay) when `bit_exact`; otherwise the bucket is denied and
// falls back to the always-correct eager prefill.
#[cfg(feature = "cuda")]
struct PrefillGraphDivergence {
    bit_exact: bool,
    max_abs_diff: f32,
    mismatched: usize,
    total: usize,
    argmax_eager: u32,
    argmax_replay: u32,
}

#[cfg(feature = "cuda")]
fn prefill_graph_divergence(
    eager: &Tensor,
    replay: &Tensor,
) -> Result<PrefillGraphDivergence, hanzo_ml::Error> {
    let eager = eager
        .to_dtype(hanzo_ml::DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let replay = replay
        .to_dtype(hanzo_ml::DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    if eager.len() != replay.len() {
        hanzo_ml::bail!(
            "prefill graph logits length mismatch: eager={} replay={}",
            eager.len(),
            replay.len()
        );
    }
    let mut max_abs_diff = 0f32;
    let mut mismatched = 0usize;
    let (mut argmax_eager, mut argmax_replay) = (0u32, 0u32);
    let (mut best_eager, mut best_replay) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
    for (i, (&e, &r)) in eager.iter().zip(replay.iter()).enumerate() {
        if e.to_bits() != r.to_bits() {
            mismatched += 1;
            max_abs_diff = max_abs_diff.max((e - r).abs());
        }
        if e > best_eager {
            best_eager = e;
            argmax_eager = i as u32;
        }
        if r > best_replay {
            best_replay = r;
            argmax_replay = i as u32;
        }
    }
    Ok(PrefillGraphDivergence {
        bit_exact: mismatched == 0,
        max_abs_diff,
        mismatched,
        total: eager.len(),
        argmax_eager,
        argmax_replay,
    })
}

// A captured dense prefill: one cuGraphLaunch replaces the ~1.5k eager kernel launches whose
// per-op CPU dispatch/alloc cost otherwise starves the GPU (measured prefill GPU util 83%).
// Keyed on the fixed [1, seq_len] bucket. `flash_params` is held so the varlen
// cumulative-seqlens device tensors the captured flash kernels reference stay live.
#[cfg(feature = "cuda")]
struct CudaPrefillGraphEntry {
    key: CudaDecodeGraphKey,
    graph: CudaGraphHandle,
    input_ids: Var,
    metadata_buffers: CudaDecodeGraphMetadataBuffers,
    _metadata: PagedAttentionInputMetadata,
    _flash_params: FlashParams,
    logits: Tensor,
}

/// Loader for a GGUF model.
pub struct GGUFLoader {
    model_id: Option<String>,
    quantized_model_id: String,
    quantized_filenames: Vec<String>,
    xlora_model_id: Option<String>,
    xlora_order: Option<Ordering>,
    no_kv_cache: bool,
    chat_template: Option<String>,
    kind: ModelKind,
    tgt_non_granular_index: Option<usize>,
    config: GGUFSpecificConfig,
    jinja_explicit: Option<String>,
    lora_adapter_ids: Option<Vec<String>>,
    /// Optional SwitchLinear MoE LoRA adapter path (`adapters.safetensors` or directory) attached
    /// as the default adapter when loading standalone `ModelSelected::LoraGGUF` without `xlora_order`.
    switch_linear_adapter: Option<String>,
    /// Optional CompressedDeltaBundle `.safetensors` path attached as the default dense residual.
    compressed_delta_bundle: Option<String>,
}

#[derive(Clone, Default)]
/// Config for a GGUF loader.
pub struct GGUFSpecificConfig {
    pub topology: Option<Topology>,
    /// YaRN context extension by this factor, declared into the file's metadata at load
    /// ([`Content::extend_context`]).
    pub rope_yarn_factor: Option<f32>,
}

#[derive(Default)]
/// A builder for a GGUF loader.
pub struct GGUFLoaderBuilder {
    model_id: Option<String>,
    quantized_model_id: String,
    quantized_filenames: Vec<String>,
    xlora_model_id: Option<String>,
    kind: ModelKind,
    xlora_order: Option<Ordering>,
    no_kv_cache: bool,
    chat_template: Option<String>,
    tgt_non_granular_index: Option<usize>,
    config: GGUFSpecificConfig,
    jinja_explicit: Option<String>,
    switch_linear_adapter: Option<String>,
    compressed_delta_bundle: Option<String>,
}

impl GGUFLoaderBuilder {
    /// Create a loader builder for a GGUF model. `tok_model_id` is the model ID where you can find a
    /// `tokenizer_config.json` file. If the `chat_template` is specified, then it will be treated as a
    /// path and used over remote files, removing all remote accesses.
    pub fn new(
        chat_template: Option<String>,
        tok_model_id: Option<String>,
        quantized_model_id: String,
        quantized_filenames: Vec<String>,
        config: GGUFSpecificConfig,
        no_kv_cache: bool,
        jinja_explicit: Option<String>,
    ) -> Self {
        let kind = ModelKind::GgufQuantized {
            quant: QuantizationKind::Gguf,
        };

        Self {
            chat_template,
            model_id: tok_model_id,
            kind,
            quantized_filenames,
            quantized_model_id,
            config,
            jinja_explicit,
            no_kv_cache,
            ..Default::default()
        }
    }

    fn with_adapter(
        mut self,
        xlora_model_id: String,
        xlora_order: Ordering,
        no_kv_cache: bool,
        tgt_non_granular_index: Option<usize>,
    ) -> Self {
        self.xlora_model_id = Some(xlora_model_id);
        self.xlora_order = Some(xlora_order);
        self.no_kv_cache = no_kv_cache;
        self.tgt_non_granular_index = tgt_non_granular_index;
        self.model_id = if let Some(id) = self.model_id {
            Some(id)
        } else {
            info!(
                "Using adapter base model ID: `{}`",
                self.xlora_order.as_ref().unwrap().base_model_id
            );
            Some(self.xlora_order.as_ref().unwrap().base_model_id.clone())
        };
        self
    }

    pub fn with_xlora(
        mut self,
        xlora_model_id: String,
        xlora_order: Ordering,
        no_kv_cache: bool,
        tgt_non_granular_index: Option<usize>,
    ) -> Self {
        self.kind = (AdapterKind::XLora, QuantizationKind::Gguf).into();

        self.with_adapter(
            xlora_model_id,
            xlora_order,
            no_kv_cache,
            tgt_non_granular_index,
        )
    }

    pub fn with_lora(mut self, lora_model_id: String, lora_order: Ordering) -> Self {
        self.kind = (AdapterKind::Lora, QuantizationKind::Gguf).into();

        self.with_adapter(lora_model_id, lora_order, false, None)
    }

    /// Attaches a per-expert BF16 SwitchLinear MoE LoRA adapter (`adapters.safetensors` or
    /// adapter directory) without requiring a legacy `xlora_order` JSON file.
    pub fn with_switch_linear_adapter(mut self, adapter_path: String) -> Self {
        self.switch_linear_adapter = Some(adapter_path);
        self
    }

    /// Attaches a compact dense behavioral / null-space residual bundle (`CompressedDeltaBundle`
    /// `.safetensors` file or directory) onto the loaded Zen 7 model without dense materialization.
    pub fn with_compressed_delta_bundle(mut self, bundle_path: String) -> Self {
        self.compressed_delta_bundle = Some(bundle_path);
        self
    }

    pub fn build(self) -> Box<dyn Loader> {
        Box::new(GGUFLoader {
            model_id: self.model_id,
            xlora_model_id: self.xlora_model_id,
            kind: self.kind,
            xlora_order: self.xlora_order,
            no_kv_cache: self.no_kv_cache,
            chat_template: self.chat_template,
            tgt_non_granular_index: self.tgt_non_granular_index,
            quantized_filenames: self.quantized_filenames,
            quantized_model_id: self.quantized_model_id,
            config: self.config,
            jinja_explicit: self.jinja_explicit,
            lora_adapter_ids: None,
            switch_linear_adapter: self.switch_linear_adapter,
            compressed_delta_bundle: self.compressed_delta_bundle,
        })
    }
}

impl GGUFLoader {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        model_id: Option<String>,
        quantized_model_id: String,
        quantized_filenames: Vec<String>,
        xlora_model_id: Option<String>,
        kind: ModelKind,
        xlora_order: Option<Ordering>,
        no_kv_cache: bool,
        chat_template: Option<String>,
        tgt_non_granular_index: Option<usize>,
        config: GGUFSpecificConfig,
        jinja_explicit: Option<String>,
    ) -> Self {
        let model_id = if let Some(id) = model_id {
            Some(id)
        } else if let Some(xlora_order) = xlora_order.clone() {
            info!(
                "Using adapter base model ID: `{}`",
                xlora_order.base_model_id
            );
            Some(xlora_order.base_model_id.clone())
        } else {
            None
        };
        Self {
            model_id,
            quantized_model_id,
            quantized_filenames,
            xlora_model_id,
            xlora_order,
            no_kv_cache,
            chat_template,
            kind,
            tgt_non_granular_index,
            config,
            jinja_explicit,
            lora_adapter_ids: None,
            switch_linear_adapter: None,
            compressed_delta_bundle: None,
        }
    }
}

impl Loader for GGUFLoader {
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
        let _progress_guard = ProgressScopeGuard::new(silent);
        let paths: anyhow::Result<Box<dyn ModelPaths>> = get_paths_gguf!(
            LocalModelPaths,
            &token_source,
            revision,
            self,
            self.quantized_model_id.clone(),
            self.quantized_filenames.clone(),
            silent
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
        mut mapper: DeviceMapSetting,
        in_situ_quant: Option<IsqType>,
        mut paged_attn_config: Option<PagedAttentionConfig>,
    ) -> Result<Arc<Mutex<dyn Pipeline + Send + Sync>>> {
        let _progress_guard = ProgressScopeGuard::new(silent);
        if in_situ_quant.is_some() {
            anyhow::bail!(
                "You are trying to in-situ quantize a GGUF model. This will not do anything."
            );
        }

        debug!("Prompt chunk size is {ATTENTION_CHUNK_SIZE}.");
        let default_adapters = crate::models::zen7_adapters::default_adapter_files(
            self.switch_linear_adapter.as_deref(),
            self.compressed_delta_bundle.as_deref(),
        );
        let measured = crate::pipeline::Measured::of(
            &**paths,
            &[],
            None,
            None,
            crate::pipeline::measured::Settings {
                adapters: &default_adapters,
                jinja_explicit: self.jinja_explicit.as_deref(),
                chat_template: self.chat_template.as_deref(),
                ..Default::default()
            },
        )?;

        let mut files = Vec::new();
        let weight_filenames: Vec<std::path::PathBuf> = paths.get_weight_filenames().to_vec();
        if hanzo_ml::quantized::expert_stream::evict_page_cache() {
            for filename in &weight_filenames {
                let _ = hanzo_ml::quantized::expert_stream::evict_file_page_cache(filename);
            }
        }
        for filename in &weight_filenames {
            files.push(hanzo_quant::pinned::open(filename)?);
        }
        if env::var("STREAM_EXPERTS").is_ok_and(|v| v != "0" && !v.is_empty()) {
            hanzo_ml::quantized::expert_stream::set_enabled(true);
        }
        let streaming_experts = hanzo_ml::quantized::expert_stream::enabled();
        let has_pinned_identity = weight_filenames
            .iter()
            .any(|p| hanzo_quant::pinned::pin(p).is_some());
        if streaming_experts && has_pinned_identity {
            anyhow::bail!(
                "Expert streaming reads expert banks from disk after the model is measured; \
                 disable --mem-budget/--stream-experts to serve a model with a pinned measured identity"
            );
        }

        let mmaps: Vec<std::sync::Arc<memmap2::Mmap>> = files
            .iter()
            .map(|f| {
                let mm = unsafe { memmap2::Mmap::map(f) }?;
                #[cfg(target_os = "linux")]
                let _ = mm.advise(if streaming_experts {
                    memmap2::Advice::Random
                } else {
                    memmap2::Advice::Sequential
                });
                Ok(std::sync::Arc::new(mm))
            })
            .collect::<std::io::Result<_>>()?;
        let mut readers = files.iter_mut().collect::<Vec<_>>();
        let mut model = Content::from_readers_with_mmaps(&mut readers, mmaps)?;
        if let Some(factor) = self.config.rope_yarn_factor {
            model.extend_context(factor)?;
        }
        // Always record shard paths so `Content::tensor_shared` can deduplicate shared PLE /
        // expert tensors across multi-model slots by `(dev, ino)`.
        model.set_stream_paths(weight_filenames.clone());

        if !silent {
            model.print_metadata()?;
        }

        let arch = model.arch();

        // If auto, convert to Map
        let num_layers = model.get_metadata()[&format!("{arch}.block_count")].to_u32()? as usize;

        let mut max_kv_tokens: Option<usize> = None;

        // Pipeline parallelism owns layer placement itself (each rank loads only its own range
        // onto its single local device) and runs eager attention, so bypass the auto device map
        // and paged-attention cache engine.
        if use_pipeline_parallel() {
            mapper = DeviceMapSetting::dummy();
            paged_attn_config = None;
        }

        if let DeviceMapSetting::Auto(params) = mapper.clone() {
            let devices = device_map::get_all_similar_devices(device)?;
            // Initial dtype
            let dtype = dtype.try_into_dtype(&devices.iter().collect::<Vec<_>>())?;

            let model = GgufDeviceMapLoaderInner {
                model: &model,
                arch,
            };

            let layer_sizes_in_bytes =
                model.layer_sizes_in_bytes("this is a dummy config!", dtype, 1, None)?;
            let non_mapped_size_in_bytes =
                model.non_mapped_size_in_bytes("this is a dummy config!", dtype, 1, None)?;
            let total_model_size_in_bytes =
                layer_sizes_in_bytes.iter().sum::<usize>() + non_mapped_size_in_bytes;

            let new = model.get_device_layers(
                "this is a dummy config!",
                num_layers,
                layer_sizes_in_bytes,
                non_mapped_size_in_bytes,
                total_model_size_in_bytes,
                &devices,
                dtype,
                &params,
                paged_attn_config.as_ref(),
            )?;
            max_kv_tokens = Some(params.max_seq_len() * params.max_batch_size());
            mapper = DeviceMapSetting::Map(new);
        }

        #[cfg(feature = "cuda")]
        if let Device::Cuda(dev) = &device {
            unsafe { dev.disable_event_tracking() };
        }
        crate::utils::cuda_mempool::set_pool_retain_all(device)?;

        let use_nccl = hanzo_quant::distributed::use_nccl();
        let available_devices = if let Ok(payload) = env::var(distributed::IS_DAEMON_FLAG) {
            let payload: WorkerTransferData = serde_json::from_str(&payload)?;
            let WorkerTransferData::Init { id: _, worker_rank } = payload;
            vec![hanzo_ml::Device::new_cuda(worker_rank + 1)?]
        } else if use_nccl {
            vec![hanzo_ml::Device::new_cuda(0)?]
        } else {
            device_map::get_all_similar_devices(device)?
        };

        let pipeline_mapper = mapper.into_mapper(
            num_layers,
            device,
            self.config.topology.as_ref(),
            &available_devices,
        )?;
        let mapper = mapper.into_mapper(
            num_layers,
            device,
            self.config.topology.as_ref(),
            &available_devices,
        )?;
        let mut layer_devices = Vec::new();
        for layer in 0..num_layers {
            let device = mapper.device_for(layer, false).cloned();
            layer_devices.push(device);
        }

        // TODO: PagedAttention is not supported with CPU for now.
        // This check is not really necessary because `get_device_layers` should prevent it.
        let mapping_uses_cpu = mapper.get_unique_devices().iter().any(Device::is_cpu);
        if mapping_uses_cpu {
            warn!("Device mapping contains a mix of GPU and CPU. There is no CPU support for PagedAttention, disabling PagedAttention.");
            paged_attn_config = None;
        }

        let GgufTokenizerConversion {
            tokenizer,
            bos,
            eos,
            unk,
        } = if paths.get_tokenizer_filename().to_string_lossy().is_empty() {
            convert_gguf_to_hf_tokenizer(&model)?
        } else {
            GgufTokenizerConversion {
                tokenizer: get_tokenizer(paths.get_tokenizer_filename(), None)?,
                bos: None,
                eos: None,
                unk: None,
            }
        };

        // Only load gguf chat template if there is nothing else
        let gguf_chat_template =
            if paths.get_template_filename().is_none() && self.chat_template.is_none() {
                get_gguf_chat_template(&model)?
            } else {
                None
            };

        let has_adapter = self.kind.is_adapted();
        let is_xlora = self.kind.is_adapted_and(|a| a.is_x_lora());

        let paged_attn_config = if matches!(self.kind, ModelKind::GgufAdapter { .. }) {
            warn!("Adapter models do not currently support PagedAttention, running without");
            None
        } else if matches!(arch, GGUFArchitecture::Deepseek2 | GGUFArchitecture::GlmDsa) {
            // quantized deepseek2 (incl. GLM-4.7-Flash, GLM-5.2) defaults to un-absorbed MLA
            // (materialized per-head K/V) on the eager, non-paged cache. `MLA_ABSORB=1` switches the
            // decode to the compressed [kv_lora, 1] latent with kv_b folded into q/out (see
            // quantized_deepseek2.rs) — device-agnostic, but still on the eager (contiguous) cache.
            // Wiring PagedAttention needs the *paged* MLA cache + FlashInfer MLA kernels (CUDA-only,
            // crate::mla::mla_decode_forward), which this eager path does not provide, so paged stays
            // off here regardless of MLA_ABSORB.
            warn!("GGUF deepseek2 (MLA) runs eager attention; paged MLA (FlashInfer) not wired (MLA_ABSORB gives the compressed-latent eager decode)");
            None
        } else {
            paged_attn_config
        };

        let model_config_metadata: ContentConfig = (&model).into();
        let internal_dtype = mapper.get_min_dtype(dtype)?;
        measured.applied("dtype", &format!("{internal_dtype:?}"));

        let model_config = {
            // Base config (quantization only):
            let quant = ModelConfig::ParamsGGUF(
                model,
                (device, mapper).into(),
                if paged_attn_config.is_some() {
                    AttentionImplementation::PagedAttention
                } else {
                    AttentionImplementation::Eager
                },
                internal_dtype,
            );

            // With optional adapter config:
            let mut adapter = None;
            if has_adapter {
                adapter.replace(ModelConfig::Adapter::try_new(
                    paths, device, silent, is_xlora,
                )?);
            }

            ModelConfig::ModelParams::new(quant, adapter)
        };

        let model_name_for_admission = self
            .model_id
            .clone()
            .unwrap_or_else(|| self.quantized_model_id.clone());
        // Atomic physical-memory admission BEFORE allocating GPU weight tensors (prevents
        // concurrent/duplicate model loads from exhausting unified RAM; deduplicates MAP_SHARED
        // host-resident PLE GGUF inodes already opened by peer processes; swap excluded).
        let admission_lease = crate::utils::memory_admission::ScopedLoadLease::acquire_for_files(
            device,
            &model_name_for_admission,
            &weight_filenames,
            0,
        )?;

        // Config into model:
        let model = match self.kind {
            ModelKind::GgufQuantized { .. } => match arch {
                GGUFArchitecture::Llama | GGUFArchitecture::Mistral3 => {
                    Model::Llama(QLlama::try_from(model_config)?)
                }
                GGUFArchitecture::Phi2 => Model::Phi2(QPhi::try_from(model_config)?),
                GGUFArchitecture::Phi3 => Model::Phi3(QPhi3::try_from(model_config)?),
                GGUFArchitecture::Gemma | GGUFArchitecture::Gemma2 => {
                    Model::Gemma(QGemma::try_from(model_config)?)
                }
                GGUFArchitecture::MiniMaxM2 => Model::MiniMax(QMiniMax::try_from(model_config)?),
                GGUFArchitecture::Starcoder2 => {
                    Model::Starcoder2(QStarcoder2::try_from(model_config)?)
                }
                GGUFArchitecture::Qwen2 => Model::Qwen(QQwen::try_from(model_config)?),
                GGUFArchitecture::Qwen3 => Model::Qwen3(QQwen3::try_from(model_config)?),
                GGUFArchitecture::Qwen3MoE => Model::Qwen3MoE(QQwen3MoE::try_from(model_config)?),
                // Qwen3-VL text backbone reuses the dense/MoE Qwen3 quantized weights.
                // Image-blind: the LLM GGUF carries only the text tower (`blk.*`); the
                // vision tower ships as a separate mmproj GGUF (not yet wired). For
                // text-only input interleaved-MRoPE == standard RoPE, so the forward is
                // bit-identical to plain Qwen3/Qwen3MoE.
                GGUFArchitecture::Qwen3Vl => Model::Qwen3(QQwen3::try_from(model_config)?),
                GGUFArchitecture::Qwen3VlMoE => Model::Qwen3MoE(QQwen3MoE::try_from(model_config)?),
                GGUFArchitecture::Qwen3Next => {
                    Model::Qwen3Next(QQwen3Next::try_from(model_config)?)
                }
                GGUFArchitecture::Qwen35 | GGUFArchitecture::Qwen35MoE => {
                    Model::Qwen35(QQwen35::try_from(model_config)?)
                }
                GGUFArchitecture::Zen6 => {
                    let mut m = QZen6::try_from(model_config)?;
                    if let Some(dir) = weight_filenames.first().and_then(|p| p.parent()) {
                        m.set_base_dir(dir.to_path_buf());
                        m.set_base_sha256(measured.base_sha256());
                        m.attach_loop_from_dir(dir)?;
                    }
                    if let Some(ref adapter_path) = self.switch_linear_adapter {
                        let spec =
                            crate::models::zen7_adapters::SwitchLinearAdapterSpec::from_path(
                                &model_name_for_admission,
                                adapter_path,
                            )?;
                        measured.require(&spec.safetensors_path)?;
                        let sku = spec.sku.clone();
                        m.register_switch_linear_adapter(spec)?;
                        m.set_default_switch_linear_adapter(sku);
                    }
                    if let Some(ref bundle_path) = self.compressed_delta_bundle {
                        let spec = crate::models::zen7_adapters::CompressedDeltaSpec::from_path(
                            &model_name_for_admission,
                            bundle_path,
                        )?;
                        measured.require(&spec.safetensors_path)?;
                        let sku = spec.sku.clone();
                        m.register_compressed_delta_bundle(spec)?;
                        m.set_default_compressed_delta_bundle(Some(sku));
                    }
                    Model::Zen6(m)
                }
                GGUFArchitecture::Deepseek2 | GGUFArchitecture::GlmDsa => {
                    Model::Deepseek2(QDeepSeek2::try_from(model_config)?)
                }
                GGUFArchitecture::Deepseek4 => {
                    Model::Deepseek4(QDeepSeek4::try_from(model_config)?)
                }
                GGUFArchitecture::GptOss => Model::GptOss(QGptOss::try_from(model_config)?),
                GGUFArchitecture::Glm4Moe => Model::Glm4Moe(QGlm4Moe::try_from(model_config)?),
                a => bail!("Unsupported architecture `{a:?}` for GGUF"),
            },
            ModelKind::GgufAdapter { adapter, .. } => match arch {
                GGUFArchitecture::Llama | GGUFArchitecture::Mistral3 => {
                    Model::XLoraLlama(XLoraQLlama::try_from(model_config)?)
                }
                GGUFArchitecture::Phi3 => Model::XLoraPhi3(XLoraQPhi3::try_from(model_config)?),
                a => bail!(
                    "Unsupported architecture `{a:?}` for GGUF {kind}",
                    kind = adapter.pretty_name()
                ),
            },
            _ => unreachable!(),
        };

        if hanzo_ml::quantized::expert_stream::enabled() {
            hanzo_ml::quantized::expert_stream::finalize();
        }

        let (cache_config, cache_engine) = if let Some(paged_attn_config) = paged_attn_config {
            let (model_config, cache_layer_devices): (&dyn ModelConfigLike, Vec<Option<Device>>) =
                match &model {
                    Model::Zen6(m) if m.paged_meta().is_some() => (
                        m.paged_meta().expect("checked"),
                        m.expand_layer_devices(&layer_devices),
                    ),
                    _ => (&model_config_metadata, layer_devices),
                };
            let cache_config = calculate_cache_config(
                paged_attn_config.mem_gpu,
                paged_attn_config.block_size,
                internal_dtype,
                paged_attn_config.cache_type,
                model_config,
                device,
                &cache_layer_devices,
                silent,
                None,
                max_kv_tokens,
            )?;
            let cache_engine = CacheEngine::new(
                model_config,
                &cache_config,
                internal_dtype,
                device,
                cache_layer_devices,
            )?;
            (Some(cache_config), Some(cache_engine))
        } else {
            (None, None)
        };

        let gen_conf: Option<GenerationConfig> = paths.get_gen_conf_filename().map(|f| {
            serde_json::from_str(&hanzo_quant::pinned::read_to_string(f).unwrap()).unwrap()
        });
        let chat_template_explicit = paths
            .get_chat_template_explicit()
            .as_ref()
            .map(|x| x.to_string_lossy().to_string());
        let mut chat_template = get_chat_template(
            paths,
            self.jinja_explicit.as_ref(),
            chat_template_explicit.as_ref(),
            self.chat_template.as_ref(),
            gguf_chat_template,
        );

        let max_seq_len = match model {
            Model::Llama(ref l) => l.max_seq_len,
            Model::Phi2(ref p) => p.max_seq_len,
            Model::XLoraLlama(ref xl) => xl.max_seq_len,
            Model::Phi3(ref p) => p.max_seq_len,
            Model::XLoraPhi3(ref p) => p.max_seq_len,
            Model::Gemma(ref p) => p.max_seq_len,
            Model::MiniMax(ref p) => p.max_seq_len,
            Model::Starcoder2(ref p) => p.max_seq_len,
            Model::Qwen(ref p) => p.max_seq_len,
            Model::Qwen3(ref p) => p.max_seq_len,
            Model::Qwen3MoE(ref p) => p.max_seq_len,
            Model::Qwen3Next(ref p) => p.max_seq_len,
            Model::Qwen35(ref p) => p.max_seq_len,
            Model::Zen6(ref p) => p.max_seq_len,
            Model::Deepseek2(ref p) => p.max_seq_len,
            Model::Deepseek4(ref p) => p.max_seq_len,
            Model::GptOss(ref p) => p.max_seq_len,
            Model::Glm4Moe(ref p) => p.max_seq_len,
        };
        let num_hidden_layers = match model {
            Model::Llama(ref model) => model.cache.normal().0.len(),
            Model::Phi2(ref model) => model.cache.normal().0.len(),
            Model::XLoraLlama(ref model) => model.cache.full().lock().len(),
            Model::Phi3(ref model) => model.cache.normal().0.len(),
            Model::XLoraPhi3(ref model) => model.cache.full().lock().len(),
            Model::Gemma(ref model) => model.cache.normal().0.len(),
            Model::MiniMax(ref model) => model.cache.normal().0.len(),
            Model::Starcoder2(ref model) => model.cache.normal().0.len(),
            Model::Qwen(ref model) => model.cache.normal().0.len(),
            Model::Qwen3(ref model) => model.cache.normal().0.len(),
            Model::Qwen3MoE(ref model) => model.cache.normal().0.len(),
            Model::Qwen35(ref model) => model.cache.hybrid().num_layers(),
            Model::Zen6(ref model) => model.cache.hybrid().num_layers(),
            Model::Qwen3Next(ref model) => model.cache.hybrid().num_layers(),
            Model::Deepseek2(ref model) => model.cache.normal().0.len(),
            Model::Deepseek4(ref model) => model.cache.normal().0.len(),
            Model::GptOss(ref model) => model.cache.normal().0.len(),
            Model::Glm4Moe(ref model) => model.cache.normal().0.len(),
        };

        if chat_template.bos_token.is_none() {
            if let Some(v) = bos {
                chat_template.bos_token = Some(BeginEndUnkPadTok(Either::Left(v)));
            }
        }
        if chat_template.eos_token.is_none() {
            if let Some(v) = eos {
                chat_template.eos_token = Some(BeginEndUnkPadTok(Either::Left(v)));
            }
        }
        if chat_template.unk_token.is_none() {
            if let Some(v) = unk {
                chat_template.unk_token = Some(BeginEndUnkPadTok(Either::Left(v)));
            }
        }

        let generation_defaults = gen_conf
            .as_ref()
            .and_then(GenerationConfig::generation_defaults);
        let eos = calculate_eos_tokens(&chat_template, gen_conf.as_ref(), &tokenizer);
        let llg_factory = build_llg_factory(tokenizer.clone(), eos.first().copied())?;
        #[cfg(feature = "cuda")]
        info!(
            "cuda_decode_graph eligibility: model={} eligible={} enabled={} single_seq_only={}",
            model.variant_name(),
            pipeline_mapper.get_unique_devices().len() <= 1
                && model.variant_supports_decode_graph_static(),
            cuda_decode_graphs_enabled(),
            model.graph_single_seq_only(),
        );
        #[cfg(feature = "rocm")]
        info!(
            "rocm_decode_graph eligibility: model={} eligible={} enabled={} single_seq_only={}",
            model.variant_name(),
            pipeline_mapper.get_unique_devices().len() <= 1
                && model.variant_supports_decode_graph_static(),
            rocm_decode_graphs_enabled(),
            model.graph_single_seq_only(),
        );
        admission_lease.commit();
        let qsa_sliding_capable = matches!(model, Model::Zen6(ref m) if m.has_qsa());
        let qsa_unlimited_active = qsa_sliding_capable
            && cache_config.is_none()
            && crate::kv_cache::QsaSlidingWindowConfig::global().is_some();
        Ok(Arc::new(Mutex::new(GGUFPipeline {
            model,
            tokenizer: tokenizer.into(),
            no_kv_cache: self.no_kv_cache,
            chat_template: Arc::new(chat_template),
            measured,
            model_id: self
                .model_id
                .clone()
                .unwrap_or(self.quantized_model_id.clone()),
            non_granular_state: self.tgt_non_granular_index.map(|tgt_non_granular_index| {
                NonGranularState {
                    non_granular_index: Arc::new(Mutex::new(0)),
                    tgt_non_granular_index,
                }
            }),
            metadata: Arc::new(GeneralMetadata {
                max_seq_len,
                llg_factory: Some(llg_factory),
                no_kv_cache: self.no_kv_cache,
                no_prefix_cache: qsa_unlimited_active,
                num_hidden_layers,
                eos_tok: eos,
                kind: self.kind.clone(),
                is_xlora,
                activation_dtype: internal_dtype,
                sliding_window: None,
                cache_config,
                cache_engine,
                model_metadata: Some(Arc::new(model_config_metadata)),
                modalities: Modalities {
                    input: vec![SupportedModality::Text],
                    output: vec![SupportedModality::Text],
                },
                qsa_sliding_capable,
            }),
            generation_defaults,
            mapper: pipeline_mapper,
            draft_proposer: None,
            drafter: None,
            weight_files: paths.get_weight_filenames().to_vec(),
            #[cfg(feature = "rocm")]
            rocm_decode_graph: std::sync::Mutex::new(RocmDecodeGraphState::default()),
            #[cfg(feature = "cuda")]
            cuda_decode_graph: std::sync::Mutex::new(CudaDecodeGraphState::default()),
            #[cfg(feature = "cuda")]
            cuda_prefill_graph: std::sync::Mutex::new(CudaPrefillGraphState::default()),
            #[cfg(feature = "vulkan")]
            vulkan_decode_graph: std::sync::Mutex::new(VulkanDecodeGraphState::default()),
            forward_telemetry: crate::pipeline::AtomicForwardStepTelemetry::default(),
        })))
    }

    fn get_id(&self) -> String {
        self.xlora_model_id
            .as_deref()
            .unwrap_or(self.model_id.as_ref().unwrap_or(&self.quantized_model_id))
            .to_string()
    }

    fn get_kind(&self) -> ModelKind {
        self.kind.clone()
    }
}

impl PreProcessingMixin for GGUFPipeline {
    fn get_chat_template(&self) -> Option<Arc<ChatTemplate>> {
        Some(self.chat_template.clone())
    }
    fn get_input_processor_config(&self) -> Option<Arc<dyn Any>> {
        None
    }
}

impl IsqPipelineMixin for GGUFPipeline {
    fn re_isq_model(&mut self, _dtype: IsqType) -> Result<()> {
        anyhow::bail!(
            "You are trying to in-situ requantize a GGML model. This will not do anything."
        )
    }
}

impl CacheManagerMixin for GGUFPipeline {
    fn clone_in_cache(&self, seqs: &mut [&mut Sequence]) {
        match self.cache() {
            EitherCache::Full(_) => FullCacheManager.clone_in_cache(self, seqs, false),
            EitherCache::Normal(_) => NormalCacheManager.clone_in_cache(self, seqs, false),
            EitherCache::Hybrid(_) => HybridCacheManager.clone_in_cache(self, seqs, false),
        }
    }
    fn clone_out_cache(&self, seqs: &mut [&mut Sequence]) {
        match self.cache() {
            EitherCache::Full(_) => FullCacheManager.clone_out_cache(self, seqs, false),
            EitherCache::Normal(_) => NormalCacheManager.clone_out_cache(self, seqs, false),
            EitherCache::Hybrid(_) => HybridCacheManager.clone_out_cache(self, seqs, false),
        }
    }
    fn set_none_cache(
        &self,
        seqs: &mut [&mut Sequence],
        reset_non_granular: bool,
        modify_draft_cache: bool,
        load_preallocated_cache: bool,
    ) {
        // A cache reset (new / restarted sequence) reallocates the naive KV buffers, so any captured
        // Vulkan decode graph — which baked the old buffer handles into its recorded commands — is now
        // stale. Park it for teardown at the next capture (inline destruction here would stall the new
        // sequence's first tokens); a later sustained generation recaptures against the fresh cache
        // and drains the parked graph then. Fold the finished sequence's length into the capture policy
        // so its workload signal counts this generation even when it ends on a clean reset.
        #[cfg(feature = "vulkan")]
        if let Ok(mut state) = self.vulkan_decode_graph.lock() {
            state.policy.end_run();
            if let Some(entry) = state.entry.take() {
                state.park(entry);
            }
        }
        match self.cache() {
            EitherCache::Full(_) => {
                FullCacheManager.set_none_cache(self, seqs, modify_draft_cache, false)
            }
            EitherCache::Normal(_) => NormalCacheManager.set_none_cache(
                self,
                seqs,
                modify_draft_cache,
                load_preallocated_cache,
            ),
            EitherCache::Hybrid(_) => HybridCacheManager.set_none_cache(
                self,
                seqs,
                modify_draft_cache,
                load_preallocated_cache,
            ),
        }
        if reset_non_granular {
            self.reset_non_granular_state()
        }
    }
    fn cache(&self) -> &EitherCache {
        match self.model {
            Model::Llama(ref model) => &model.cache,
            Model::Phi2(ref model) => &model.cache,
            Model::XLoraLlama(ref model) => &model.cache,
            Model::Phi3(ref model) => &model.cache,
            Model::XLoraPhi3(ref model) => &model.cache,
            Model::Gemma(ref model) => &model.cache,
            Model::MiniMax(ref model) => &model.cache,
            Model::Starcoder2(ref model) => &model.cache,
            Model::Qwen(ref model) => &model.cache,
            Model::Qwen3(ref model) => &model.cache,
            Model::Qwen3MoE(ref model) => &model.cache,
            Model::Qwen35(ref model) => &model.cache,
            Model::Zen6(ref model) => &model.cache,
            Model::Qwen3Next(ref model) => &model.cache,
            Model::Deepseek2(ref model) => &model.cache,
            Model::Deepseek4(ref model) => &model.cache,
            Model::GptOss(ref model) => &model.cache,
            Model::Glm4Moe(ref model) => &model.cache,
        }
    }
}

impl MetadataMixin for GGUFPipeline {
    fn device(&self) -> Device {
        match self.model {
            Model::Llama(ref model) => model.device.clone(),
            Model::Phi2(ref model) => model.device.clone(),
            Model::XLoraLlama(ref model) => model.device.clone(),
            Model::Phi3(ref model) => model.device.clone(),
            Model::XLoraPhi3(ref model) => model.device.clone(),
            Model::Gemma(ref model) => model.device.clone(),
            Model::MiniMax(ref model) => model.device.clone(),
            Model::Starcoder2(ref model) => model.device.clone(),
            Model::Qwen(ref model) => model.device.clone(),
            Model::Qwen3(ref model) => model.device.clone(),
            Model::Qwen3MoE(ref model) => model.device.clone(),
            Model::Qwen35(ref model) => model.device.clone(),
            Model::Zen6(ref model) => model.device.clone(),
            Model::Qwen3Next(ref model) => model.device.clone(),
            Model::Deepseek2(ref model) => model.device.clone(),
            Model::Deepseek4(ref model) => model.device.clone(),
            Model::GptOss(ref model) => model.device.clone(),
            Model::Glm4Moe(ref model) => model.device.clone(),
        }
    }
    fn tokenizer(&self) -> Option<Arc<Tokenizer>> {
        Some(self.tokenizer.clone())
    }
    fn name(&self) -> String {
        self.model_id.clone()
    }
    fn measured(&self) -> Option<Arc<crate::pipeline::Measured>> {
        Some(self.measured.clone())
    }
    fn reset_non_granular_state(&self) {
        if let Some(s) = self.non_granular_state.as_ref() {
            *self.cache().full().get_scalings_cache() = None;
            *get_mut_arcmutex!(s.non_granular_index) = 0;
        }
    }
    fn cleanup_cuda_graphs(&self) {
        #[cfg(feature = "cuda")]
        {
            // The engine calls cleanup while its CUDA worker is still alive.
            // Report the observed path, not just the CUDA_GRAPHS env toggle.
            let mut state = self
                .cuda_decode_graph
                .lock()
                .expect("CUDA graph mutex poisoned");
            info!(
                "cuda_decode_graph summary: model={} eligible={} enabled={} single_seq_only={} captures={} replays={} evictions={} eager_steps={} disabled={}",
                self.model.variant_name(),
                self.model_supports_decode_graph(),
                cuda_decode_graphs_enabled(),
                self.model.graph_single_seq_only(),
                state.captures,
                state.replays,
                state.evictions,
                state.eager_steps,
                state.disabled,
            );
            state.entries.clear();
        }
        #[cfg(feature = "rocm")]
        {
            let mut state = self
                .rocm_decode_graph
                .lock()
                .expect("ROCm graph mutex poisoned");
            info!(
                "rocm_decode_graph summary: model={} eligible={} enabled={} single_seq_only={} captures={} replays={} evictions={} eager_steps={} disabled={}",
                self.model.variant_name(),
                self.model_supports_decode_graph(),
                rocm_decode_graphs_enabled(),
                self.model.graph_single_seq_only(),
                state.captures,
                state.replays,
                state.evictions,
                state.eager_steps,
                state.disabled,
            );
            state.entries.clear();
        }
    }
    fn get_metadata(&self) -> Arc<GeneralMetadata> {
        self.metadata.clone()
    }
    fn generation_defaults(&self) -> Option<crate::ModelGenerationDefaults> {
        self.generation_defaults.clone()
    }
    fn device_mapper(&self) -> Option<&dyn DeviceMapper> {
        Some(&*self.mapper)
    }
}

impl GGUFPipeline {
    fn draft_needs_target_hiddens(&self) -> bool {
        match self.model {
            Model::Qwen35(ref model) => {
                self.draft_proposer
                    .as_ref()
                    .is_some_and(|p| p.needs_target_hiddens())
                    && !model.spec_capture.is_forward_paused()
            }
            Model::Zen6(ref model) => {
                self.draft_proposer
                    .as_ref()
                    .is_some_and(|p| p.needs_target_hiddens())
                    && !model.spec_capture.is_forward_paused()
            }
            _ => self
                .draft_proposer
                .as_ref()
                .is_some_and(|p| p.needs_target_hiddens()),
        }
    }

    fn sync_model_spec_capture(&self) {
        let capture = self.draft_needs_target_hiddens();
        let is_mtp = self.drafter.as_ref().is_some_and(|d| {
            matches!(
                d.kind,
                crate::speculative::SpeculativeAttachKind::Mtp { .. }
            )
        });
        match self.model {
            Model::Qwen35(ref model) if is_mtp => model.set_store_spec(capture),
            Model::Zen6(ref model) if is_mtp => model.set_store_spec(capture),
            Model::Deepseek2(ref model) => model.set_store_spec_hidden(capture),
            Model::Deepseek4(ref model) => model.set_store_spec_hidden(capture),
            _ => {}
        }
    }
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
impl GGUFPipeline {
    /// Whether the active model variant's decode forward is position-invariant under
    /// graph capture, i.e. it reads its RoPE rotation from the device `metadata.rope_positions`
    /// tensor (refreshed in place between replays) rather than baking a host `seqlen_offset`.
    ///
    /// Qwen3, Qwen3MoE and dense Llama (also Mistral, which shares the llama arch)
    /// qualify: their `forward` honors `metadata.rope_positions` for the seq_len==1
    /// decode step (`RotaryEmbedding::forward_positions` -> on-device cos/sin gather via
    /// `apply_rotary_positions_qk`), so the captured RoPE index advances with the
    /// in-place-refreshed buffer instead of freezing at the warmup position. The other
    /// archs (Phi2/Qwen(2)/Starcoder2/...) still take the host path
    /// `RotaryEmbedding::forward` -> `cos.narrow(0, seqlen_offset, 1)`, a view whose
    /// storage offset is FROZEN at capture and never advances on replay (the classic
    /// frozen-position bug -> garbage from ~token 2); they fall back to the
    /// always-correct eager path. MoE Llama (Mixtral-style) is excluded too — its expert
    /// routing host-syncs (`.to_vec2()`) cannot be captured (see
    /// `QLlama::supports_decode_graph`). XLora / Phi3 are excluded for the same
    /// position-invariance reason or signature mismatch. This is the single
    /// source of truth for decode-graph eligibility, shared by the CUDA and ROCm graph
    /// paths (both capture the identical device-generic model forward).
    fn model_supports_decode_graph(&self) -> bool {
        // Captures must stay on one GPU; a cross-device RoPE copy freezes its positions.
        self.mapper.get_unique_devices().len() <= 1
            && self.model.variant_supports_decode_graph_static()
    }

    /// Runs the decode forward for the graph-eligible variants with the supplied
    /// (rebound) paged metadata. Mirrors the eager dispatch in `forward_inputs`
    /// exactly so the captured forward is identical to what the eager path runs.
    /// Device-agnostic: the captured kernels are the same for CUDA and ROCm.
    #[allow(clippy::too_many_arguments)]
    fn run_decode_forward(
        &self,
        input_ids: &Tensor,
        ngram_embed: Option<&Tensor>,
        seqlen_offsets: &[usize],
        context_lens: Vec<(usize, usize)>,
        paged_attn_meta: Option<(Vec<(Tensor, Tensor)>, &PagedAttentionInputMetadata)>,
        passes: &[usize],
        adapter_skus: &[Option<String>],
    ) -> Result<Tensor, hanzo_ml::Error> {
        match self.model {
            Model::Llama(ref model) => {
                model.forward(input_ids, seqlen_offsets, context_lens, paged_attn_meta)
            }
            Model::Qwen(ref model) => {
                model.forward(input_ids, seqlen_offsets, context_lens, paged_attn_meta)
            }
            Model::Qwen3(ref model) => model.forward(
                input_ids,
                seqlen_offsets,
                context_lens,
                &FlashParams::empty(true),
                paged_attn_meta,
            ),
            Model::Qwen3MoE(ref model) => {
                model.forward(input_ids, seqlen_offsets, context_lens, paged_attn_meta)
            }
            Model::Qwen35(ref model) => {
                model.forward(input_ids, seqlen_offsets, context_lens, paged_attn_meta)
            }
            Model::Zen6(ref model) => {
                let ngram_embed = ngram_embed.ok_or_else(|| {
                    hanzo_ml::Error::msg("decode graph: missing precomputed Zen6 n-gram embed")
                })?;
                model.forward_decode_graph_with_passes_and_adapters(
                    input_ids,
                    ngram_embed,
                    seqlen_offsets,
                    context_lens,
                    paged_attn_meta,
                    passes,
                    adapter_skus,
                )
            }
            Model::Deepseek2(ref model) => {
                model.forward(input_ids, seqlen_offsets, context_lens, paged_attn_meta)
            }
            Model::Deepseek4(ref model) => {
                model.forward(input_ids, seqlen_offsets, context_lens, paged_attn_meta)
            }
            _ => hanzo_ml::bail!("decode graph: unsupported model variant"),
        }
    }

    /// Variants whose captured decode graph is only replay-valid for batch == 1: Qwen35 bakes the
    /// recurrent-pool slot offset, and MoE variants at batch > 1 route through
    /// `indexed_moe_grouped`, whose host-side counting sort is structurally uncapturable (RED-1 --
    /// capture would bake garbage routing into every replay; ml now bails there, so gating here
    /// keeps batch > 1 MoE decode on the always-correct eager path instead of thrashing capture).
    fn model_decode_graph_single_seq_only(&self) -> bool {
        self.model.graph_single_seq_only()
    }
}

#[cfg(feature = "cuda")]
impl GGUFPipeline {
    /// Attempts to satisfy a single decode step via a captured CUDA graph. Returns
    /// `Ok(None)` when the graph path does not apply (caller runs eager). The GGUF
    /// analog of `NormalPipeline::try_cuda_decode_graph_forward`, structured like the
    /// ROCm path below: on a capture failure it disables the path and returns the
    /// already-correct warmup logits instead of propagating (no lost/recomputed token).
    #[allow(clippy::too_many_arguments)]
    fn try_cuda_decode_graph_forward(
        &self,
        input_ids: &Tensor,
        prior: &[Vec<u32>],
        seqlen_offsets: &[usize],
        context_lens: &[(usize, usize)],
        kv_cache: &[(Tensor, Tensor)],
        metadata: &PagedAttentionInputMetadata,
        pinned_snapshot: Option<&Arc<crate::memory::OverlaySnapshot>>,
        memory_scope: &crate::memory::RequestMemoryScope,
        passes: &[usize],
        adapter_skus: &[Option<String>],
    ) -> Result<Option<Tensor>, hanzo_ml::Error> {
        use crate::models::zen7_telemetry::{self, DecodeGraphFallbackReason as FallbackReason};
        let (batch, q_len) = input_ids.dims2()?;
        // Only steady-state single-token decode with paged metadata present and no
        // prefix-cache prefill in flight.
        if q_len != 1 || metadata.is_first_prompt_chunk || metadata.num_cached_tokens.is_some() {
            zen7_telemetry::record_decode_graph_fallback(FallbackReason::PrefillOrCachedTokens);
            return Ok(None);
        }
        if !cuda_decode_graphs_enabled()
            || !self.model_supports_decode_graph()
            || metadata.disable_cuda_graphs
            || !input_ids.device().is_cuda()
        {
            zen7_telemetry::record_decode_graph_fallback(FallbackReason::DisabledOrUnsupported);
            return Ok(None);
        }
        if self.draft_needs_target_hiddens() {
            zen7_telemetry::record_decode_graph_fallback(FallbackReason::DraftNeedsTargetHiddens);
            return Ok(None);
        }
        if self.model_decode_graph_single_seq_only() && batch != 1 {
            zen7_telemetry::record_decode_graph_fallback(FallbackReason::BatchGtOne);
            return Ok(None);
        }
        if seqlen_offsets.len() != batch || context_lens.len() != batch {
            zen7_telemetry::record_decode_graph_fallback(FallbackReason::Other);
            return Ok(None);
        }
        if let Model::Zen6(ref model) = self.model {
            if let Some(reason) = model.decode_graph_ineligible_reason(seqlen_offsets) {
                zen7_telemetry::record_decode_graph_fallback(reason);
                return Ok(None);
            }
        }
        let max_kv_len = metadata
            .max_context_len
            .unwrap_or_else(|| seqlen_offsets.iter().copied().max().unwrap_or(0) + 1);
        if let Some(ref lsa_cfg) = crate::attention::LsaConfig::global() {
            if lsa_cfg.active_for_seq_len(max_kv_len) {
                zen7_telemetry::record_decode_graph_fallback(FallbackReason::LsaActive);
                return Ok(None);
            }
        }
        if passes.len() > 1 && passes.windows(2).any(|w| w[0] != w[1]) {
            zen7_telemetry::record_decode_graph_fallback(FallbackReason::Other);
            return Ok(None);
        }
        let Some(cache_config) = self.metadata.cache_config.as_ref() else {
            zen7_telemetry::record_decode_graph_fallback(FallbackReason::Other);
            return Ok(None);
        };
        let block_size = cache_config.block_size;
        let overlay_snap = match (pinned_snapshot, &self.model) {
            (Some(s), Model::Zen6(_)) => Some(Arc::clone(s)),
            (None, Model::Zen6(ref model)) => model.memory_overlay_snapshot()?,
            _ => None,
        };
        if let Some(ref snap) = overlay_snap {
            if snap.has_contextual_gate {
                zen7_telemetry::record_decode_graph_fallback(FallbackReason::ContextualMemoryGate);
                return Ok(None);
            }
            if snap.has_value_proj_delta {
                zen7_telemetry::record_decode_graph_fallback(FallbackReason::ValueProjDelta);
                return Ok(None);
            }
            if batch > 1 && snap.is_active() {
                zen7_telemetry::record_decode_graph_fallback(FallbackReason::BatchGtOne);
                return Ok(None);
            }
        }
        let active_state_indices = if batch > 1 {
            self.model.active_recurrent_state_indices()
        } else {
            None
        };
        let overlay_rev = overlay_snap.as_ref().map_or(0, |s| s.rev);
        let effective_passes = match self.model {
            Model::Zen6(ref model) => model.effective_decode_passes(passes),
            _ => 1,
        };
        if crate::recurrence::step_auto_halt() && effective_passes > 1 {
            return Ok(None);
        }
        let qsa_cfg = match self.model {
            Model::Zen6(ref model) => model.qsa_config(),
            _ => None,
        };
        if let Some(cfg) = qsa_cfg {
            let is_packed_u32_kv = cache_config.cache_type.is_packed_quant()
                || kv_cache
                    .iter()
                    .any(|(k, _)| k.dtype() == hanzo_ml::DType::U32);
            if is_packed_u32_kv
                && crate::models::qsa::decode_graph_needs_packed_kv_read(cfg, seqlen_offsets)
            {
                zen7_telemetry::record_decode_graph_fallback(FallbackReason::Other);
                return Ok(None);
            }
        }
        let pers_pin = match self.model {
            Model::Zen6(ref model) => model.pin_decode_personalization(adapter_skus)?,
            _ => crate::models::zen7_adapters::Zen7PersonalizationPin::none(0),
        };
        let pool_gen = self.model.recurrent_pool_generation();
        let pers_gen = pers_pin.personalization_gen;
        let is_personalized = pers_pin.is_personalized;
        let key = CudaDecodeGraphKey::new(input_ids, metadata, block_size)?
            .with_recurrent_slot(self.model.active_recurrent_slot())
            .with_recurrent_pool_gen(pool_gen)
            .with_overlay_rev(overlay_rev)
            .with_passes(effective_passes)
            .with_personalization(pers_pin.personalization_sig, pers_gen)
            .with_qsa_mode(qsa_cfg, seqlen_offsets, metadata, block_size);

        let mut state = self
            .cuda_decode_graph
            .lock()
            .expect("CUDA graph mutex poisoned");
        // Drop any graphs captured against an older recurrent pool allocation or older
        // personalization generation before checking the cache so freed device pointers are
        // never replayed and unmounted adapters/deltas release their pins immediately.
        state.entries.retain(|entry| {
            entry.key.recurrent_pool_gen() == pool_gen
                && entry.key.personalization_gen() == pers_gen
        });
        state.denied.retain(|denied| {
            denied.recurrent_pool_gen() == pool_gen && denied.personalization_gen() == pers_gen
        });
        if state.disabled {
            zen7_telemetry::record_decode_graph_fallback(FallbackReason::DisabledOrUnsupported);
            return Ok(None);
        }
        if state.denied.contains(&key) {
            zen7_telemetry::record_decode_graph_fallback(FallbackReason::CaptureDenied);
            return Ok(None);
        }

        // Defer CUDA graph capture while FP8 (`F8E4M3`) KV scale calibration is still active
        // so `kv_scale_update` is never baked into the captured graph.
        let is_fp8_kv = kv_cache
            .first()
            .is_some_and(|(k, _)| k.dtype() == hanzo_ml::DType::F8E4M3);
        if is_fp8_kv
            && state.eager_steps
                < crate::paged_attention::layers::paged_attention::KV_SCALE_UPDATE_ITERATION as u64
        {
            state.eager_steps += 1;
            zen7_telemetry::record_decode_graph_fallback(FallbackReason::Fp8KvWarmup);
            return Ok(None);
        }

        let ngram_embed = match self.model {
            Model::Zen6(ref model) => Some(model.compute_decode_ngram_embed_pinned_with_host(
                prior,
                input_ids,
                metadata.decode_tokens_cpu.as_deref(),
                overlay_snap.as_ref(),
                memory_scope,
            )?),
            _ => None,
        };

        // Cache hit: refresh the stable buffers in place and replay in one launch.
        if let Some(pos) = state.entries.iter().position(|entry| entry.key == key) {
            let mut entry = state.entries.remove(pos);
            entry.input_ids.set(input_ids)?;
            if let (Some(var), Some(embed)) = (&entry.ngram_embed, &ngram_embed) {
                var.set(embed)?;
            }
            entry.metadata_buffers.copy_from_with_recurrent(
                metadata,
                seqlen_offsets,
                active_state_indices.as_ref(),
            )?;
            entry.graph.launch()?;
            self.model
                .advance_hybrid_seqlen_offset(seqlen_offsets, effective_passes);
            self.forward_telemetry.record_decode_replay();
            zen7_telemetry::record_decode_graph_replay(is_personalized);
            state.replays += 1;
            let logits = entry.logits.clone();
            state.entries.push(entry);
            return Ok(Some(logits));
        }

        // Cache miss: allocate the stable rebound metadata buffers (including QSA control buffers)
        // before enabling the capture HtoD cache so warmup and capture run the exact same kernels
        // and warm up every DSL/FlashAttention cache before `cuStreamBeginCapture`.
        let Device::Cuda(cuda_device) = input_ids.device() else {
            zen7_telemetry::record_decode_graph_fallback(FallbackReason::DisabledOrUnsupported);
            return Ok(None);
        };
        let (metadata_buffers, rebound_metadata) =
            CudaDecodeGraphMetadataBuffers::new_with_qsa_and_recurrent(
                metadata,
                seqlen_offsets,
                block_size,
                qsa_cfg,
                active_state_indices.as_ref(),
            )?;
        let _htod_cache_guard = cuda_device.enable_cuda_graph_htod_cache();

        let warmup_logits = self.run_decode_forward(
            input_ids,
            ngram_embed.as_ref(),
            seqlen_offsets,
            context_lens.to_vec(),
            Some((kv_cache.to_vec(), &rebound_metadata)),
            passes,
            adapter_skus,
        )?;
        input_ids.device().synchronize()?;

        let capture_key = key.clone();
        let capture_res = {
            let _no_obs = crate::recurrence::suppress_observation_for_capture();
            self.capture_cuda_decode_graph(
                key,
                input_ids,
                ngram_embed.as_ref(),
                &warmup_logits,
                seqlen_offsets,
                context_lens,
                kv_cache,
                metadata_buffers,
                rebound_metadata,
                pers_pin,
                passes,
                adapter_skus,
            )
        };
        match capture_res {
            Ok(entry) => {
                if state.entries.len() >= CUDA_DECODE_GRAPH_CACHE_CAPACITY {
                    state.entries.remove(0);
                    state.evictions += 1;
                    zen7_telemetry::record_decode_graph_eviction();
                }
                state.entries.push(entry);
                state.captures += 1;
                // Graph capture also executes an eager warmup forward.
                state.eager_steps += 1;
                self.forward_telemetry.record_decode_capture();
                zen7_telemetry::record_decode_graph_capture();
            }
            Err(err) => {
                warn!("CUDA decode graph capture failed (passes={effective_passes}): {err}");
                zen7_telemetry::record_decode_graph_fallback(FallbackReason::CaptureFailed);
                let state = &mut *state;
                crate::pipeline::record_capture_failure(
                    &mut state.denied,
                    &mut state.disabled,
                    &mut state.entries,
                    capture_key,
                    effective_passes,
                );
            }
        }
        Ok(Some(warmup_logits))
    }

    /// Captures the decode forward into a CUDA graph against stable metadata and output buffers.
    /// Mirrors `NormalPipeline::capture_cuda_decode_graph` but dispatches the GGUF
    /// `run_decode_forward` (no position_ids/flash_meta) instead of the safetensors
    /// `ModelForwardContext`.
    #[allow(clippy::too_many_arguments)]
    fn capture_cuda_decode_graph(
        &self,
        key: CudaDecodeGraphKey,
        input_ids: &Tensor,
        ngram_embed: Option<&Tensor>,
        warmup_logits: &Tensor,
        seqlen_offsets: &[usize],
        context_lens: &[(usize, usize)],
        kv_cache: &[(Tensor, Tensor)],
        metadata_buffers: CudaDecodeGraphMetadataBuffers,
        rebound_metadata: PagedAttentionInputMetadata,
        personalization_pin: crate::models::zen7_adapters::Zen7PersonalizationPin,
        passes: &[usize],
        adapter_skus: &[Option<String>],
    ) -> Result<CudaDecodeGraphEntry, hanzo_ml::Error> {
        let input_ids_var = Var::from_tensor(input_ids)?;
        let ngram_embed_var = ngram_embed.map(Var::from_tensor).transpose()?;
        let graph_input_ids = input_ids_var.as_detached_tensor();
        let graph_ngram_embed = ngram_embed_var.as_ref().map(Var::as_detached_tensor);

        let (graph, logits) =
            capture_cuda_graph_with_output(graph_input_ids.device(), warmup_logits, || {
                self.run_decode_forward(
                    &graph_input_ids,
                    graph_ngram_embed.as_ref(),
                    seqlen_offsets,
                    context_lens.to_vec(),
                    Some((kv_cache.to_vec(), &rebound_metadata)),
                    passes,
                    adapter_skus,
                )
            })?;

        Ok(CudaDecodeGraphEntry {
            key,
            graph,
            input_ids: input_ids_var,
            ngram_embed: ngram_embed_var,
            metadata_buffers,
            _metadata: rebound_metadata,
            _personalization_pin: personalization_pin,
            logits,
        })
    }

    /// Disables the CUDA decode graph fast path after a capture/replay failure and
    /// clears the cache so the pipeline falls back to eager. Mirrors
    /// `NormalPipeline::disable_cuda_decode_graph`.
    fn disable_cuda_decode_graph(&self, err: &hanzo_ml::Error) {
        let mut state = self
            .cuda_decode_graph
            .lock()
            .expect("CUDA graph mutex poisoned");
        if !state.disabled {
            warn!("CUDA decode graphs disabled after capture/replay error: {err}");
        }
        state.disabled = true;
        state.entries.clear();
    }

    /// Dense fixed-shape prefill: only the pre-norm dense-attention Qwen3 GGUF variant on a single
    /// device. MoE routing (Qwen3MoE/Qwen35) is a host-side counting sort that cannot be captured;
    /// multi-device freezes RoPE under capture. Both fall through to the always-correct eager path.
    fn model_supports_prefill_graph(&self) -> bool {
        self.mapper.get_unique_devices().len() <= 1 && matches!(self.model, Model::Qwen3(_))
    }

    /// Runs the dense prefill forward for graph-eligible variants with the supplied (rebound) paged
    /// metadata and the real varlen `flash_params`. Mirrors the eager Qwen3 dispatch in
    /// `forward_inputs` so the captured forward is identical to what the eager path runs.
    fn run_prefill_forward(
        &self,
        input_ids: &Tensor,
        seqlen_offsets: &[usize],
        context_lens: Vec<(usize, usize)>,
        flash_params: &FlashParams,
        paged_attn_meta: Option<(Vec<(Tensor, Tensor)>, &PagedAttentionInputMetadata)>,
    ) -> Result<Tensor, hanzo_ml::Error> {
        match self.model {
            Model::Qwen3(ref model) => model.forward(
                input_ids,
                seqlen_offsets,
                context_lens,
                flash_params,
                paged_attn_meta,
            ),
            _ => hanzo_ml::bail!("prefill graph: unsupported model variant"),
        }
    }

    /// Attempts to satisfy a full dense prefill via a captured CUDA graph. Returns `Ok(None)` when
    /// the graph path does not apply (caller runs eager). One `cuGraphLaunch` replaces the ~1.5k
    /// eager launches whose per-op CPU dispatch/alloc gaps hold prefill GPU util at ~83%.
    /// Gated to the offset-0 single-sequence first prompt chunk, where the causal mask, RoPE
    /// positions and varlen cumulative-seqlens are all fixed for the `[1, seq_len]` bucket, so only
    /// the token ids and the KV slot mapping need refreshing between replays. On any capture/replay
    /// error the path disables and returns the already-correct warmup logits (no lost token).
    #[allow(clippy::too_many_arguments)]
    fn try_cuda_prefill_graph_forward(
        &self,
        input_ids: &Tensor,
        seqlen_offsets: &[usize],
        context_lens: &[(usize, usize)],
        kv_cache: &[(Tensor, Tensor)],
        metadata: &PagedAttentionInputMetadata,
        flash_params: &FlashParams,
    ) -> Result<Option<Tensor>, hanzo_ml::Error> {
        if !cuda_prefill_graphs_enabled() || !self.model_supports_prefill_graph() {
            return Ok(None);
        }
        let (batch, q_len) = input_ids.dims2()?;
        let lsa_active = crate::attention::LsaConfig::global().is_some_and(|lsa_cfg| {
            let max_kv_len = metadata.max_context_len.unwrap_or_else(|| {
                seqlen_offsets
                    .iter()
                    .copied()
                    .max()
                    .unwrap_or(0)
                    .saturating_add(q_len)
            });
            lsa_cfg.active_for_seq_len(max_kv_len)
        });
        if self.draft_needs_target_hiddens() || lsa_active {
            return Ok(None);
        }
        // Offset-0 first prompt chunk only: the mask/positions/cumulative-seqlens are then fixed for
        // the bucket. Chunked prefill (offset > 0), prefix-cache reuse and graph-disabled requests
        // stay eager.
        if !metadata.is_first_prompt_chunk
            || metadata.disable_cuda_graphs
            || metadata.num_cached_tokens.is_some()
        {
            return Ok(None);
        }
        if batch != 1
            || q_len <= 1
            || seqlen_offsets.len() != 1
            || seqlen_offsets[0] != 0
            || context_lens.len() != 1
            || !input_ids.device().is_cuda()
        {
            return Ok(None);
        }
        let Some(cache_config) = self.metadata.cache_config.as_ref() else {
            return Ok(None);
        };
        let block_size = cache_config.block_size;
        let key = CudaDecodeGraphKey::new(input_ids, metadata, block_size)?;

        let mut state = self
            .cuda_prefill_graph
            .lock()
            .expect("CUDA prefill graph mutex poisoned");
        if state.disabled || state.denied.iter().any(|denied| *denied == key) {
            return Ok(None);
        }

        // Cache hit: refresh the stable token-id and slot-mapping buffers in place, replay in one launch.
        if let Some(pos) = state.entries.iter().position(|entry| entry.key == key) {
            let mut entry = state.entries.remove(pos);
            entry.input_ids.set(input_ids)?;
            entry.metadata_buffers.copy_from(metadata, seqlen_offsets)?;
            entry.graph.launch()?;
            self.forward_telemetry.record_prefill_replay();
            let logits = entry.logits.clone();
            state.entries.push(entry);
            return Ok(Some(logits));
        }

        // Cache miss: run a real (eager) warmup prefill so the caller gets correct logits, then
        // capture a graph for subsequent same-bucket prefills. Hold the HtoD cache guard across both
        // so host->device copies (positions, mask, cumulative-seqlens) use stable staging.
        let Device::Cuda(cuda_device) = input_ids.device() else {
            return Ok(None);
        };
        let _htod_cache_guard = cuda_device.enable_cuda_graph_htod_cache();

        let warmup_logits = self.run_prefill_forward(
            input_ids,
            seqlen_offsets,
            context_lens.to_vec(),
            flash_params,
            Some((kv_cache.to_vec(), metadata)),
        )?;
        input_ids.device().synchronize()?;

        match self.capture_cuda_prefill_graph(
            key.clone(),
            input_ids,
            &warmup_logits,
            seqlen_offsets,
            context_lens,
            kv_cache,
            metadata,
            flash_params,
            block_size,
        ) {
            Ok(entry) => {
                // Verify the captured graph reproduces the eager warmup logits bit-for-bit before
                // ever serving a replay: launch it once against the same (unchanged) input buffers
                // and compare. A shape that is not bit-exact is denied and stays eager, so default-on
                // only serves verified-exact graphs. This one extra launch amortizes over all replays.
                match self.verify_prefill_graph(&entry, &warmup_logits) {
                    Ok(div) if div.bit_exact => {
                        info!(
                            "CUDA prefill graph verified bit-exact for [1,{q_len}] ({} logits, argmax {})",
                            div.total, div.argmax_eager
                        );
                        if state.entries.len() >= CUDA_DECODE_GRAPH_CACHE_CAPACITY {
                            state.entries.remove(0);
                        }
                        state.entries.push(entry);
                        self.forward_telemetry.record_prefill_capture();
                    }
                    Ok(div) => {
                        warn!(
                            "CUDA prefill graph NOT bit-exact for [1,{q_len}]: {}/{} logits differ, max|Δ|={:.3e}, argmax eager={} replay={}; denying bucket (eager fallback)",
                            div.mismatched, div.total, div.max_abs_diff, div.argmax_eager, div.argmax_replay
                        );
                        state.denied.push(key);
                    }
                    Err(err) => {
                        warn!("CUDA prefill graph verification failed for [1,{q_len}]; denying bucket: {err}");
                        state.denied.push(key);
                    }
                }
            }
            Err(err) => {
                if !state.disabled {
                    warn!(
                        "CUDA prefill graph capture failed; falling back to eager prefill: {err}"
                    );
                }
                state.disabled = true;
                state.entries.clear();
            }
        }
        Ok(Some(warmup_logits))
    }

    /// Launches a freshly-captured prefill graph once (inputs unchanged from the warmup) and returns
    /// the bitwise eager-vs-replay logits comparison. A synchronize bounds the replay so the readback
    /// sees the completed graph.
    fn verify_prefill_graph(
        &self,
        entry: &CudaPrefillGraphEntry,
        warmup_logits: &Tensor,
    ) -> Result<PrefillGraphDivergence, hanzo_ml::Error> {
        entry.graph.launch()?;
        warmup_logits.device().synchronize()?;
        prefill_graph_divergence(warmup_logits, &entry.logits)
    }

    /// Captures the dense prefill forward into a CUDA graph against stable input-id and metadata
    /// buffers. Mirrors `capture_cuda_decode_graph` but dispatches `run_prefill_forward` with the
    /// varlen `flash_params`, whose cumulative-seqlens device tensors are held live in the entry.
    #[allow(clippy::too_many_arguments)]
    fn capture_cuda_prefill_graph(
        &self,
        key: CudaDecodeGraphKey,
        input_ids: &Tensor,
        warmup_logits: &Tensor,
        seqlen_offsets: &[usize],
        context_lens: &[(usize, usize)],
        kv_cache: &[(Tensor, Tensor)],
        metadata: &PagedAttentionInputMetadata,
        flash_params: &FlashParams,
        block_size: usize,
    ) -> Result<CudaPrefillGraphEntry, hanzo_ml::Error> {
        let input_ids_var = Var::from_tensor(input_ids)?;
        let (metadata_buffers, rebound_metadata) =
            CudaDecodeGraphMetadataBuffers::new(metadata, seqlen_offsets, block_size)?;
        let graph_input_ids = input_ids_var.as_detached_tensor();

        let (graph, logits) =
            capture_cuda_graph_with_output(graph_input_ids.device(), warmup_logits, || {
                self.run_prefill_forward(
                    &graph_input_ids,
                    seqlen_offsets,
                    context_lens.to_vec(),
                    flash_params,
                    Some((kv_cache.to_vec(), &rebound_metadata)),
                )
            })?;

        Ok(CudaPrefillGraphEntry {
            key,
            graph,
            input_ids: input_ids_var,
            metadata_buffers,
            _metadata: rebound_metadata,
            _flash_params: flash_params.clone(),
            logits,
        })
    }

    /// Disables the CUDA prefill graph fast path after a capture/replay failure and clears the
    /// cache so the pipeline falls back to eager.
    fn disable_cuda_prefill_graph(&self, err: &hanzo_ml::Error) {
        let mut state = self
            .cuda_prefill_graph
            .lock()
            .expect("CUDA prefill graph mutex poisoned");
        if !state.disabled {
            warn!("CUDA prefill graphs disabled after capture/replay error: {err}");
        }
        state.disabled = true;
        state.entries.clear();
    }
}

#[cfg(feature = "rocm")]
impl GGUFPipeline {
    /// Attempts to satisfy a single decode step via a captured HIP graph. Returns
    /// `Ok(None)` when the graph path does not apply (caller runs eager). Mirrors
    /// `NormalPipeline::try_cuda_decode_graph_forward`.
    #[allow(clippy::too_many_arguments)]
    fn try_rocm_decode_graph_forward(
        &self,
        input_ids: &Tensor,
        prior: &[Vec<u32>],
        seqlen_offsets: &[usize],
        context_lens: &[(usize, usize)],
        kv_cache: &[(Tensor, Tensor)],
        metadata: &PagedAttentionInputMetadata,
        pinned_snapshot: Option<&Arc<crate::memory::OverlaySnapshot>>,
        memory_scope: &crate::memory::RequestMemoryScope,
        passes: &[usize],
        adapter_skus: &[Option<String>],
    ) -> Result<Option<Tensor>, hanzo_ml::Error> {
        use crate::models::zen7_telemetry::{self, DecodeGraphFallbackReason as FallbackReason};
        let (batch, q_len) = input_ids.dims2()?;
        if q_len != 1 || metadata.is_first_prompt_chunk || metadata.num_cached_tokens.is_some() {
            zen7_telemetry::record_decode_graph_fallback(FallbackReason::PrefillOrCachedTokens);
            return Ok(None);
        }
        if !rocm_decode_graphs_enabled()
            || !self.model_supports_decode_graph()
            || metadata.disable_cuda_graphs
            || !input_ids.device().is_rocm()
        {
            zen7_telemetry::record_decode_graph_fallback(FallbackReason::DisabledOrUnsupported);
            return Ok(None);
        }
        if self.model_decode_graph_single_seq_only() && batch != 1 {
            zen7_telemetry::record_decode_graph_fallback(FallbackReason::BatchGtOne);
            return Ok(None);
        }
        if seqlen_offsets.len() != batch || context_lens.len() != batch {
            zen7_telemetry::record_decode_graph_fallback(FallbackReason::Other);
            return Ok(None);
        }
        if let Model::Zen6(ref model) = self.model {
            if let Some(reason) = model.decode_graph_ineligible_reason(seqlen_offsets) {
                zen7_telemetry::record_decode_graph_fallback(reason);
                return Ok(None);
            }
        }
        let lsa_active = crate::attention::LsaConfig::global().is_some_and(|lsa_cfg| {
            let max_kv_len = metadata.max_context_len.unwrap_or_else(|| {
                seqlen_offsets
                    .iter()
                    .copied()
                    .max()
                    .unwrap_or(0)
                    .saturating_add(1)
            });
            lsa_cfg.active_for_seq_len(max_kv_len)
        });
        if self.draft_needs_target_hiddens() {
            zen7_telemetry::record_decode_graph_fallback(FallbackReason::DraftNeedsTargetHiddens);
            return Ok(None);
        }
        if lsa_active {
            zen7_telemetry::record_decode_graph_fallback(FallbackReason::LsaActive);
            return Ok(None);
        }
        let Some(cache_config) = self.metadata.cache_config.as_ref() else {
            zen7_telemetry::record_decode_graph_fallback(FallbackReason::Other);
            return Ok(None);
        };
        let block_size = cache_config.block_size;
        let overlay_snap = match (pinned_snapshot, &self.model) {
            (Some(s), Model::Zen6(_)) => Some(Arc::clone(s)),
            (None, Model::Zen6(ref model)) => model.memory_overlay_snapshot()?,
            _ => None,
        };
        if let Some(ref snap) = overlay_snap {
            if snap.has_contextual_gate {
                zen7_telemetry::record_decode_graph_fallback(FallbackReason::ContextualMemoryGate);
                return Ok(None);
            }
            if snap.has_value_proj_delta {
                zen7_telemetry::record_decode_graph_fallback(FallbackReason::ValueProjDelta);
                return Ok(None);
            }
            if batch > 1 && snap.is_active() {
                zen7_telemetry::record_decode_graph_fallback(FallbackReason::BatchGtOne);
                return Ok(None);
            }
        }
        let active_state_indices = if batch > 1 {
            self.model.active_recurrent_state_indices()
        } else {
            None
        };
        let overlay_rev = overlay_snap.as_ref().map_or(0, |s| s.rev);
        let effective_passes = match self.model {
            Model::Zen6(ref model) => model.effective_decode_passes(passes),
            _ => 1,
        };
        if crate::recurrence::step_auto_halt() && effective_passes > 1 {
            return Ok(None);
        }
        let qsa_cfg = match self.model {
            Model::Zen6(ref model) => model.qsa_config(),
            _ => None,
        };
        if let Some(cfg) = qsa_cfg {
            let is_packed_u32_kv = cache_config.cache_type.is_packed_quant()
                || kv_cache
                    .iter()
                    .any(|(k, _)| k.dtype() == hanzo_ml::DType::U32);
            if is_packed_u32_kv
                && crate::models::qsa::decode_graph_needs_packed_kv_read(cfg, seqlen_offsets)
            {
                zen7_telemetry::record_decode_graph_fallback(FallbackReason::Other);
                return Ok(None);
            }
        }
        let pers_pin = match self.model {
            Model::Zen6(ref model) => model.pin_decode_personalization(adapter_skus)?,
            _ => crate::models::zen7_adapters::Zen7PersonalizationPin::none(0),
        };
        let pool_gen = self.model.recurrent_pool_generation();
        let pers_gen = pers_pin.personalization_gen;
        let is_personalized = pers_pin.is_personalized;
        let key = RocmDecodeGraphKey::new(input_ids, metadata, block_size)?
            .with_recurrent_slot(self.model.active_recurrent_slot())
            .with_recurrent_pool_gen(pool_gen)
            .with_overlay_rev(overlay_rev)
            .with_passes(effective_passes)
            .with_personalization(pers_pin.personalization_sig, pers_gen)
            .with_qsa_mode(qsa_cfg, seqlen_offsets, metadata, block_size);

        let mut state = self
            .rocm_decode_graph
            .lock()
            .expect("ROCm graph mutex poisoned");
        state.entries.retain(|entry| {
            entry.key.recurrent_pool_gen() == pool_gen
                && entry.key.personalization_gen() == pers_gen
        });
        state.denied.retain(|denied_key| {
            denied_key.recurrent_pool_gen() == pool_gen
                && denied_key.personalization_gen() == pers_gen
        });
        if state.disabled {
            zen7_telemetry::record_decode_graph_fallback(FallbackReason::DisabledOrUnsupported);
            return Ok(None);
        }
        if state.denied.contains(&key) {
            zen7_telemetry::record_decode_graph_fallback(FallbackReason::CaptureDenied);
            return Ok(None);
        }

        let ngram_embed = match self.model {
            Model::Zen6(ref model) => Some(model.compute_decode_ngram_embed_pinned_with_host(
                prior,
                input_ids,
                metadata.decode_tokens_cpu.as_deref(),
                overlay_snap.as_ref(),
                memory_scope,
            )?),
            _ => None,
        };

        // Cache hit: refresh the stable buffers in place and replay in one launch.
        if let Some(pos) = state.entries.iter().position(|entry| entry.key == key) {
            let mut entry = state.entries.remove(pos);
            entry.input_ids.set(input_ids)?;
            if let (Some(var), Some(embed)) = (&entry.ngram_embed, &ngram_embed) {
                var.set(embed)?;
            }
            entry.metadata_buffers.copy_from_with_recurrent(
                metadata,
                seqlen_offsets,
                active_state_indices.as_ref(),
            )?;
            entry.graph.launch()?;
            self.model
                .advance_hybrid_seqlen_offset(seqlen_offsets, effective_passes);
            self.forward_telemetry.record_decode_replay();
            zen7_telemetry::record_decode_graph_replay(is_personalized);
            state.replays += 1;
            let logits = entry.logits.clone();
            if std::env::var("ROCM_GRAPH_DEBUG").is_ok() {
                let flat = logits.flatten_all().ok();
                let amax = flat
                    .as_ref()
                    .and_then(|t| t.argmax(hanzo_ml::D::Minus1).ok())
                    .and_then(|t| t.to_scalar::<u32>().ok());
                tracing::info!(
                    "[graph-replay] in_tok={:?} argmax={:?}",
                    input_ids
                        .flatten_all()
                        .ok()
                        .and_then(|t| t.to_vec1::<u32>().ok()),
                    amax
                );
            }
            state.entries.push(entry);
            return Ok(Some(logits));
        }

        let (metadata_buffers, rebound_metadata) =
            RocmDecodeGraphMetadataBuffers::new_with_qsa_and_recurrent(
                metadata,
                seqlen_offsets,
                block_size,
                qsa_cfg,
                active_state_indices.as_ref(),
            )?;
        let warmup_logits = self.run_decode_forward(
            input_ids,
            ngram_embed.as_ref(),
            seqlen_offsets,
            context_lens.to_vec(),
            Some((kv_cache.to_vec(), &rebound_metadata)),
            passes,
            adapter_skus,
        )?;
        input_ids.device().synchronize()?;

        let capture_key = key.clone();
        let capture_res = {
            let _no_obs = crate::recurrence::suppress_observation_for_capture();
            self.capture_rocm_decode_graph(
                key,
                input_ids,
                ngram_embed.as_ref(),
                seqlen_offsets,
                context_lens,
                kv_cache,
                metadata_buffers,
                rebound_metadata,
                pers_pin,
                passes,
                adapter_skus,
            )
        };
        match capture_res {
            Ok(entry) => {
                if state.entries.len() >= ROCM_DECODE_GRAPH_CACHE_CAPACITY {
                    state.entries.remove(0);
                    state.evictions += 1;
                    zen7_telemetry::record_decode_graph_eviction();
                }
                state.entries.push(entry);
                state.captures += 1;
                state.eager_steps += 1;
                self.forward_telemetry.record_decode_capture();
                zen7_telemetry::record_decode_graph_capture();
            }
            Err(err) => {
                warn!("ROCm decode graph capture failed (passes={effective_passes}): {err}");
                zen7_telemetry::record_decode_graph_fallback(FallbackReason::CaptureFailed);
                let state = &mut *state;
                crate::pipeline::record_capture_failure(
                    &mut state.denied,
                    &mut state.disabled,
                    &mut state.entries,
                    capture_key,
                    effective_passes,
                );
            }
        }
        Ok(Some(warmup_logits))
    }

    /// Captures the decode forward into a HIP graph against stable metadata
    /// buffers. Mirrors `NormalPipeline::capture_cuda_decode_graph`.
    #[allow(clippy::too_many_arguments)]
    fn capture_rocm_decode_graph(
        &self,
        key: RocmDecodeGraphKey,
        input_ids: &Tensor,
        ngram_embed: Option<&Tensor>,
        seqlen_offsets: &[usize],
        context_lens: &[(usize, usize)],
        kv_cache: &[(Tensor, Tensor)],
        metadata_buffers: RocmDecodeGraphMetadataBuffers,
        rebound_metadata: PagedAttentionInputMetadata,
        personalization_pin: crate::models::zen7_adapters::Zen7PersonalizationPin,
        passes: &[usize],
        adapter_skus: &[Option<String>],
    ) -> Result<RocmDecodeGraphEntry, hanzo_ml::Error> {
        use crate::pipeline::rocm_graph::{
            begin_rocm_capture, end_rocm_capture_discard, rocm_device,
        };

        let input_ids_var = Var::from_tensor(input_ids)?;
        let ngram_embed_var = ngram_embed.map(Var::from_tensor).transpose()?;
        let graph_input_ids = input_ids_var.as_detached_tensor();
        let graph_ngram_embed = ngram_embed_var.as_ref().map(Var::as_detached_tensor);
        let device = rocm_device(graph_input_ids.device())?;

        device.begin_graph_capture_scope();
        let _gdn_capture_guard = crate::models::gdn::enter_graph_capture();

        begin_rocm_capture(&device)?;
        let logits = match self.run_decode_forward(
            &graph_input_ids,
            graph_ngram_embed.as_ref(),
            seqlen_offsets,
            context_lens.to_vec(),
            Some((kv_cache.to_vec(), &rebound_metadata)),
            passes,
            adapter_skus,
        ) {
            Ok(logits) => logits,
            Err(err) => {
                end_rocm_capture_discard(&device);
                device.end_graph_capture_scope();
                return Err(err);
            }
        };

        let graph = match RocmGraphHandle::end_capture(&device) {
            Ok(Some(graph)) => graph,
            Ok(None) => {
                let _ = device.synchronize();
                device.end_graph_capture_scope();
                return Err(hanzo_ml::Error::msg("ROCm graph capture returned no graph"));
            }
            Err(err) => {
                end_rocm_capture_discard(&device);
                device.end_graph_capture_scope();
                return Err(err);
            }
        };
        device.end_graph_capture_scope();

        graph.upload()?;

        Ok(RocmDecodeGraphEntry {
            key,
            graph,
            input_ids: input_ids_var,
            ngram_embed: ngram_embed_var,
            metadata_buffers,
            _metadata: rebound_metadata,
            _personalization_pin: personalization_pin,
            logits,
        })
    }

    /// Disables the ROCm decode graph fast path after a capture/replay failure and
    /// clears the cache so the pipeline falls back to eager. Mirrors
    /// `NormalPipeline::disable_cuda_decode_graph`.
    fn disable_rocm_decode_graph(&self, err: &hanzo_ml::Error) {
        let mut state = self
            .rocm_decode_graph
            .lock()
            .expect("ROCm graph mutex poisoned");
        if !state.disabled {
            warn!("ROCm decode graphs disabled after capture/replay error: {err}");
        }
        state.disabled = true;
        state.entries.clear();
    }
}

/// The per-model surface the Vulkan decode command-graph seam drives: the eager warmup `forward`, the
/// capture-time `forward_vk_graph`, and the three KV/attention accessors that let one captured graph
/// replay a strictly-sequential continuation. One abstraction over every graph-eligible GGUF text model
/// (dense Qwen2 + Qwen3-MoE today) keeps `try_vulkan_decode_graph_forward` model-agnostic — adding a
/// model is one match arm plus the thin methods on that model, which already exist as its inherent API.
#[cfg(feature = "vulkan")]
trait VulkanDecodeGraphModel {
    fn forward(
        &self,
        x: &Tensor,
        start_offsets: &[usize],
        context_lens: Vec<(usize, usize)>,
    ) -> Result<Tensor, hanzo_ml::Error>;
    fn forward_vk_graph(
        &self,
        x: &Tensor,
        start_offsets: &[usize],
        context_lens: Vec<(usize, usize)>,
        positions: &Tensor,
        vk_graph: &hanzo_ml::VkGraphAttn,
    ) -> Result<Tensor, hanzo_ml::Error>;
    fn vk_build_graph_attn(&self, seq_k: usize) -> Result<hanzo_ml::VkGraphAttn, hanzo_ml::Error>;
    fn vk_kv_capacity(&self) -> Option<usize>;
    fn vk_advance_kv_len(&self, len: usize) -> Result<(), hanzo_ml::Error>;
}

// Thin adapters: each delegates to the model's inherent method (inherent items win in `Type::method`
// path resolution, so this never recurses), so the graph logic lives once in the model and once in the
// seam. The two models' inherent methods are identical in signature by construction.
#[cfg(feature = "vulkan")]
impl VulkanDecodeGraphModel for QQwen {
    fn forward(
        &self,
        x: &Tensor,
        start_offsets: &[usize],
        context_lens: Vec<(usize, usize)>,
    ) -> Result<Tensor, hanzo_ml::Error> {
        QQwen::forward(self, x, start_offsets, context_lens, None)
    }
    fn forward_vk_graph(
        &self,
        x: &Tensor,
        start_offsets: &[usize],
        context_lens: Vec<(usize, usize)>,
        positions: &Tensor,
        vk_graph: &hanzo_ml::VkGraphAttn,
    ) -> Result<Tensor, hanzo_ml::Error> {
        QQwen::forward_vk_graph(self, x, start_offsets, context_lens, positions, vk_graph)
    }
    fn vk_build_graph_attn(&self, seq_k: usize) -> Result<hanzo_ml::VkGraphAttn, hanzo_ml::Error> {
        QQwen::vk_build_graph_attn(self, seq_k)
    }
    fn vk_kv_capacity(&self) -> Option<usize> {
        QQwen::vk_kv_capacity(self)
    }
    fn vk_advance_kv_len(&self, len: usize) -> Result<(), hanzo_ml::Error> {
        QQwen::vk_advance_kv_len(self, len)
    }
}

#[cfg(feature = "vulkan")]
impl VulkanDecodeGraphModel for QQwen3MoE {
    fn forward(
        &self,
        x: &Tensor,
        start_offsets: &[usize],
        context_lens: Vec<(usize, usize)>,
    ) -> Result<Tensor, hanzo_ml::Error> {
        QQwen3MoE::forward(self, x, start_offsets, context_lens, None)
    }
    fn forward_vk_graph(
        &self,
        x: &Tensor,
        start_offsets: &[usize],
        context_lens: Vec<(usize, usize)>,
        positions: &Tensor,
        vk_graph: &hanzo_ml::VkGraphAttn,
    ) -> Result<Tensor, hanzo_ml::Error> {
        QQwen3MoE::forward_vk_graph(self, x, start_offsets, context_lens, positions, vk_graph)
    }
    fn vk_build_graph_attn(&self, seq_k: usize) -> Result<hanzo_ml::VkGraphAttn, hanzo_ml::Error> {
        QQwen3MoE::vk_build_graph_attn(self, seq_k)
    }
    fn vk_kv_capacity(&self) -> Option<usize> {
        QQwen3MoE::vk_kv_capacity(self)
    }
    fn vk_advance_kv_len(&self, len: usize) -> Result<(), hanzo_ml::Error> {
        QQwen3MoE::vk_advance_kv_len(self, len)
    }
}

#[cfg(feature = "vulkan")]
impl VulkanDecodeGraphModel for QQwen3 {
    fn forward(
        &self,
        x: &Tensor,
        start_offsets: &[usize],
        context_lens: Vec<(usize, usize)>,
    ) -> Result<Tensor, hanzo_ml::Error> {
        QQwen3::forward(
            self,
            x,
            start_offsets,
            context_lens,
            &crate::pipeline::text_models_inputs_processor::FlashParams::empty(true),
            None,
        )
    }
    fn forward_vk_graph(
        &self,
        x: &Tensor,
        start_offsets: &[usize],
        context_lens: Vec<(usize, usize)>,
        positions: &Tensor,
        vk_graph: &hanzo_ml::VkGraphAttn,
    ) -> Result<Tensor, hanzo_ml::Error> {
        QQwen3::forward_vk_graph(self, x, start_offsets, context_lens, positions, vk_graph)
    }
    fn vk_build_graph_attn(&self, seq_k: usize) -> Result<hanzo_ml::VkGraphAttn, hanzo_ml::Error> {
        QQwen3::vk_build_graph_attn(self, seq_k)
    }
    fn vk_kv_capacity(&self) -> Option<usize> {
        QQwen3::vk_kv_capacity(self)
    }
    fn vk_advance_kv_len(&self, len: usize) -> Result<(), hanzo_ml::Error> {
        QQwen3::vk_advance_kv_len(self, len)
    }
}

#[cfg(feature = "vulkan")]
impl GGUFPipeline {
    /// Attempts to satisfy a single Vulkan decode step via the captured command-graph. Returns
    /// `Ok(None)` when the graph path does not apply (caller runs eager). Unlike the paged ROCm/CUDA
    /// analogs this drives the model's NAIVE KV cache directly (no paged metadata): each replay
    /// refreshes exactly four buffers in place — the input token, the RoPE/KV-slot position, and the
    /// attended span `seq_k` — and re-submits the recorded forward once. Fail-closed: on any
    /// capture/replay error the path disables and the always-correct eager decode continues.
    fn try_vulkan_decode_graph_forward(
        &self,
        input_ids: &Tensor,
        seqlen_offsets: &[usize],
        context_lens: &[(usize, usize)],
    ) -> Result<Option<Tensor>, hanzo_ml::Error> {
        let lsa_active = crate::attention::LsaConfig::global().is_some_and(|lsa_cfg| {
            let max_kv_len = seqlen_offsets
                .iter()
                .copied()
                .max()
                .unwrap_or(0)
                .saturating_add(1);
            lsa_cfg.active_for_seq_len(max_kv_len)
        });
        if !crate::perf_flags::vulkan_graphs_enabled()
            || self.draft_needs_target_hiddens()
            || lsa_active
        {
            return Ok(None);
        }
        // The decode graph captures the model's NAIVE-KV forward (metadata=None). When PagedAttention is
        // active (cache_engine present) the forward takes the paged attention arm, which unwraps the paged
        // metadata a naive capture does not supply -- so stay eager whenever paged is configured. Shared
        // guard for every graph-eligible model (qwen2 / qwen3 / qwen3-moe); benign today (GGUF bench runs
        // eager-attention, cache_engine=None) but fail-closed if paged ever coexists with the graph path.
        if self.metadata.cache_engine.is_some() {
            return Ok(None);
        }
        // Steady-state single-token decode on a Vulkan device only. Prefill (q_len > 1) stays eager.
        let (batch, q_len) = input_ids.dims2()?;
        if q_len != 1 || batch != 1 || seqlen_offsets.len() != 1 || context_lens.len() != 1 {
            return Ok(None);
        }
        if !matches!(input_ids.device(), Device::Vulkan(_)) {
            return Ok(None);
        }
        // The naive-KV-cache decode graph drives every graph-eligible GGUF text model through one
        // model-agnostic seam (dense Qwen2, dense Qwen3, Qwen3-MoE); other variants stay on the eager path.
        let model: &dyn VulkanDecodeGraphModel = match &self.model {
            Model::Qwen(model) => model,
            Model::Qwen3(model) => model,
            Model::Qwen3MoE(model) => model,
            _ => return Ok(None),
        };

        let position = seqlen_offsets[0];
        let seq_k = position + 1;

        let mut state = self
            .vulkan_decode_graph
            .lock()
            .expect("Vulkan graph mutex poisoned");
        if state.disabled {
            return Ok(None);
        }

        // One tick per decode step, before either path: advances the run and, on a position that does
        // not continue the last one, folds the finished sequence's length into the workload signal.
        let run = state.policy.tick(position);

        // Cache hit: refresh the four stable buffers in place and replay in one submit.
        if let Some(mut entry) = state.entry.take() {
            // Replay only a STRICTLY sequential continuation of the captured sequence on the same KV
            // buffers: the next position must be exactly the one the graph is primed for, and still
            // within the captured capacity (a grow reallocates the cache buffer the graph baked in).
            // Any mismatch means a reset / different sequence — drop the graph (entry falls out of
            // scope here, NOT put back) and fall back to eager; the next cache-miss recaptures.
            if position == entry.next_position && position < entry.capacity {
                entry.input_ids.set(input_ids)?;
                let pos_t = Tensor::from_vec(vec![position as u32], (1,), input_ids.device())?;
                entry.positions.set(&pos_t)?;
                entry.attn.set_seq_k(seq_k)?;
                // The `set` refreshes record device copies into the eager batch (input token, position);
                // drain them (and any staged meta upload) so the replay — a SEPARATE queue submit —
                // reads the fresh values, not the stale capture-time buffers. Without this the graph
                // replays against last token's inputs: fluent but STALE output.
                input_ids.device().synchronize()?;
                entry.graph.replay()?;
                let logits = entry.logits.clone();
                // Advance the host KV length so the cache stays consistent for a later eager fallback
                // or capacity-boundary recapture (the graph did the on-device write to slot `position`).
                model.vk_advance_kv_len(seq_k)?;
                entry.next_position = position + 1;
                state.entry = Some(entry);
                return Ok(Some(logits));
            }
            // Guard failed: either a different sequence (the tick above already folded the old run and
            // began a new one) or the same sequence past the captured capacity (the tick continued the
            // run, so a recapture follows once eager). Either way park the stale graph for teardown at
            // the next capture and fall back to eager for this token.
            state.park(entry);
            return Ok(None);
        }

        // Cache miss: run an eager warmup forward first (correct first token + cache populate), then
        // capture a graph for the subsequent tokens. If capture fails we keep the warmup logits and
        // disable the path (fail-closed), so no token is lost or recomputed.
        let warmup_logits = model.forward(input_ids, seqlen_offsets, context_lens.to_vec())?;

        // Capture only once this sequence's run reaches the point the policy judges worthwhile for the
        // observed workload -- `None` means the typical generation is too short to repay a capture, so
        // this workload stays fully eager and can never be slower than the eager path.
        match state.policy.capture_after() {
            Some(after) if run >= after => {}
            _ => return Ok(Some(warmup_logits)),
        }

        // Tear down any graphs retired by earlier sequence switches now, adjacent to the capture we
        // are about to pay for: this is the one point that is expensive anyway, mid-sustained-
        // generation, and never a first token (see `retired`).
        state.retired.clear();
        // Drain the warmup so the capture records against a settled device rather than trailing eager
        // work. This belongs to capture, not to the warmup: the pre-capture decodes above return
        // without it and so cost exactly what the eager path costs.
        input_ids.device().synchronize()?;
        match self.capture_vulkan_decode_graph(input_ids, seqlen_offsets, context_lens, position) {
            Ok(entry) => {
                tracing::info!(
                    "vulkan decode graph: captured {} dispatches at position {} (KV capacity {}); replaying subsequent tokens",
                    entry.graph.n_dispatch(),
                    position,
                    entry.capacity
                );
                state.entry = Some(entry);
            }
            Err(err) => {
                if !state.disabled {
                    warn!(
                        "Vulkan decode graph capture failed; falling back to eager decode: {err}"
                    );
                }
                state.disabled = true;
                state.entry = None;
            }
        }
        Ok(Some(warmup_logits))
    }

    /// Captures the naive-KV-cache decode forward into a replayable Vulkan command-graph against stable
    /// per-token buffers. Mirrors `capture_rocm_decode_graph` but binds this pipeline's own scale/meta
    /// attention buffers and a shared position buffer for the device-offset KV append. On any error the
    /// in-flight capture is aborted so the eager path can resume on a clean submitter.
    fn capture_vulkan_decode_graph(
        &self,
        input_ids: &Tensor,
        seqlen_offsets: &[usize],
        context_lens: &[(usize, usize)],
        position: usize,
    ) -> Result<VulkanDecodeGraphEntry, hanzo_ml::Error> {
        let model: &dyn VulkanDecodeGraphModel = match &self.model {
            Model::Qwen(model) => model,
            Model::Qwen3(model) => model,
            Model::Qwen3MoE(model) => model,
            _ => hanzo_ml::bail!("vulkan decode graph: unsupported model variant"),
        };
        let Device::Vulkan(vdev) = input_ids.device().clone() else {
            hanzo_ml::bail!("vulkan decode graph: input not on a vulkan device");
        };
        let capacity = model.vk_kv_capacity().ok_or_else(|| {
            hanzo_ml::Error::msg("vulkan decode graph: KV cache not allocated after warmup")
        })?;

        // Stable per-token inputs: the token id (embedding gather reads it) and the u32 position
        // (RoPE + device-offset KV append read it). Refreshed in place before each replay.
        let input_ids_var = Var::from_tensor(input_ids)?;
        let pos_t = Tensor::from_vec(vec![position as u32], (1,), input_ids.device())?;
        let positions_var = Var::from_tensor(&pos_t)?;
        // Shared attention buffers; seq_k is the initial attended span, advanced per replay.
        let attn = model.vk_build_graph_attn(position + 1)?;

        vdev.begin_graph_capture()?;
        let logits = match model.forward_vk_graph(
            &input_ids_var.as_detached_tensor(),
            seqlen_offsets,
            context_lens.to_vec(),
            positions_var.as_tensor(),
            &attn,
        ) {
            Ok(logits) => logits,
            Err(err) => {
                vdev.abort_graph_capture();
                return Err(err);
            }
        };
        let graph = vdev.end_graph_capture()?;

        // No verification replay here, deliberately. The paged prefill graph self-checks bit-exact
        // (`verify_prefill_graph`) because its slot-mapped KV makes a re-launch idempotent; naive-KV
        // decode has no such safety. A verify replay would re-drive the device KV append for `position`
        // and risk double-advancing the running cache length -- a self-check that can corrupt the very
        // state it guards. The CUDA and ROCm decode captures omit it for the same reason. Decode
        // correctness rests on the structural guards (strict sequential position < capacity,
        // sync-before-replay, paged fail-closed) and the ship-time byte-identity gate
        // (scripts/bench_vk_graph.sh), not on a KV-mutating replay.
        Ok(VulkanDecodeGraphEntry {
            graph,
            attn,
            input_ids: input_ids_var,
            positions: positions_var,
            logits,
            capacity,
            // The graph is captured for `position`; the first replay is the next token in sequence.
            next_position: position + 1,
        })
    }

    /// Disables the Vulkan decode graph fast path after a capture/replay failure and drops the captured
    /// graph so the pipeline falls back to the always-correct eager decode.
    fn disable_vulkan_decode_graph(&self, err: &hanzo_ml::Error) {
        let mut state = self
            .vulkan_decode_graph
            .lock()
            .expect("Vulkan graph mutex poisoned");
        if !state.disabled {
            warn!("Vulkan decode graphs disabled after capture/replay error: {err}");
        }
        state.disabled = true;
        state.entry = None;
    }
}

#[async_trait::async_trait]
impl Pipeline for GGUFPipeline {
    fn pipeline_parallel_worker(&self) -> Result<(), hanzo_ml::Error> {
        loop {
            let cont = match self.model {
                Model::Llama(ref m) => pp_worker_step(m)?,
                Model::Qwen3(ref m) => pp_worker_step(m)?,
                Model::Qwen3MoE(ref m) => pp_worker_step(m)?,
                Model::Qwen3Next(ref m) => pp_worker_step(m)?,
                Model::Deepseek2(ref m) => pp_worker_step(m)?,
                _ => {
                    hanzo_ml::bail!("pipeline parallelism is not wired for this GGUF architecture")
                }
            };
            if !cont {
                break;
            }
        }
        Ok(())
    }

    fn forward_inputs(
        &mut self,
        inputs: Box<dyn Any>,
        return_raw_logits: bool,
    ) -> Result<ForwardInputsResult, hanzo_ml::Error> {
        let ModelInputs {
            input_ids,
            input_ids_full,
            prior,
            seqlen_offsets,
            seqlen_offsets_full,
            context_lens,
            position_ids: _, // NOTE(hanzoai): ignore, it is for phi3
            paged_attn_meta,
            flash_meta,
            flash_meta_full,
            memory_snapshots,
            memory_scopes,
            passes,
            adapter_skus,
            latent_edits,
            latent_edit_recorders,
        } = *inputs.downcast().expect("Downcast failed.");
        #[cfg(any(feature = "cuda", feature = "rocm", feature = "vulkan"))]
        let latent_edit_active = latent_edits.iter().any(Option::is_some);
        #[cfg(any(feature = "cuda", feature = "rocm", feature = "vulkan"))]
        let adapter_active = latent_edit_active
            || match &self.model {
                Model::Zen6(m) => {
                    m.has_default_switch_linear_adapter()
                        || m.has_default_compressed_delta_bundle()
                        || adapter_skus.iter().any(|s| {
                            s.as_deref().is_some_and(|sku| {
                                m.has_switch_linear_adapter(sku)
                                    || m.has_compressed_delta_bundle(sku)
                            })
                        })
                }
                _ => false,
            };
        #[cfg(any(feature = "cuda", feature = "rocm"))]
        let graph_pinned_snapshot = if memory_snapshots.len() == 1 {
            memory_snapshots[0].as_ref()
        } else {
            None
        };
        #[cfg(any(feature = "cuda", feature = "rocm"))]
        let fail_closed_scope = crate::memory::RequestMemoryScope::none();
        #[cfg(any(feature = "cuda", feature = "rocm"))]
        let graph_memory_scope = if memory_scopes.len() == 1 {
            &memory_scopes[0]
        } else {
            &fail_closed_scope
        };
        let metadata = self.get_metadata();
        let max_passes = passes
            .iter()
            .copied()
            .max()
            .unwrap_or_else(|| self.recurrence().map_or(1, |l| l.default));
        let paged_attn_meta = match (&metadata.cache_engine, &paged_attn_meta) {
            (Some(engine), Some(meta)) => {
                engine.ensure_passes(max_passes)?;
                Some((engine.get_kv_cache().clone(), meta))
            }
            (Some(_), None) => {
                // This can happen if Rust-side user code is wrong
                hanzo_ml::bail!("Forward step expected a PagedAttention input metadata. This was not provided, please ensure that the scheduler config is correctly configured for PagedAttention.")
            }
            (None, Some(_)) => {
                // This should never happen but we handle it anyway
                hanzo_ml::bail!("Forward step got a PagedAttention input metadata but there is no cache engine. Please raise an issue.")
            }
            (None, None) => None,
        };
        self.sync_model_spec_capture();
        // Vulkan decode command-graph fast path. The Vulkan naive-KV-cache decode has no paged
        // metadata (so the ROCm/CUDA blocks below never fire); this replays the captured single-token
        // forward (or captures it on the first decode step) instead of re-recording ~1.7k dispatches
        // each token. Gated to single-token decode internally; fail-closed to eager on any error.
        #[cfg(feature = "vulkan")]
        if !adapter_active {
            match self.try_vulkan_decode_graph_forward(&input_ids, &seqlen_offsets, &context_lens) {
                Ok(Some(logits)) => {
                    return if return_raw_logits {
                        Ok(ForwardInputsResult::RawLogits { logits })
                    } else {
                        Ok(ForwardInputsResult::CausalGeneration { logits })
                    };
                }
                Ok(None) => {}
                Err(err) => self.disable_vulkan_decode_graph(&err),
            }
        }
        // ROCm/HIP decode graph fast path. On a steady-state single-token decode
        // with paged metadata present, replay the captured graph (or capture it on
        // the first such step) instead of re-launching every kernel eagerly. On any
        // capture/replay error we disable the path and fall through to eager so a
        // stale-state replay can never silently corrupt tokens. Other devices and
        // non-decode steps skip straight to the eager dispatch below.
        #[cfg(feature = "rocm")]
        if !latent_edits.iter().any(Option::is_some) {
            if let Some((ref kv_cache, meta)) = paged_attn_meta {
                match self.try_rocm_decode_graph_forward(
                    &input_ids,
                    &prior,
                    &seqlen_offsets,
                    &context_lens,
                    kv_cache,
                    meta,
                    graph_pinned_snapshot,
                    graph_memory_scope,
                    &passes,
                    &adapter_skus,
                ) {
                    Ok(Some(logits)) => {
                        return if return_raw_logits {
                            Ok(ForwardInputsResult::RawLogits { logits })
                        } else {
                            Ok(ForwardInputsResult::CausalGeneration { logits })
                        };
                    }
                    Ok(None) => {}
                    Err(err) => self.disable_rocm_decode_graph(&err),
                }
            }
        }
        // CUDA decode graph fast path. Same contract as the ROCm block above: on a
        // steady-state single-token decode with paged metadata present, replay (or
        // capture) the graph instead of re-launching ~hundreds of kernels eagerly.
        // Active SwitchLinear adapters, CompressedDeltaBundles, and DeltaStacks are
        // graph-safe via RAII `Zen7PersonalizationPin` and keyed by `(sig, gen)`.
        #[cfg(feature = "cuda")]
        if !latent_edits.iter().any(Option::is_some) {
            if let Some((ref kv_cache, meta)) = paged_attn_meta {
                match self.try_cuda_decode_graph_forward(
                    &input_ids,
                    &prior,
                    &seqlen_offsets,
                    &context_lens,
                    kv_cache,
                    meta,
                    graph_pinned_snapshot,
                    graph_memory_scope,
                    &passes,
                    &adapter_skus,
                ) {
                    Ok(Some(logits)) => {
                        return if return_raw_logits {
                            Ok(ForwardInputsResult::RawLogits { logits })
                        } else {
                            Ok(ForwardInputsResult::CausalGeneration { logits })
                        };
                    }
                    Ok(None) => {}
                    Err(err) => self.disable_cuda_decode_graph(&err),
                }
            }
        }
        // CUDA dense-prefill graph fast path. On an offset-0 single-sequence first prompt chunk,
        // replay (or capture) the whole prefill as one graph launch instead of re-dispatching ~1.5k
        // eager kernels whose per-op CPU cost starves the GPU. Same fail-closed contract as decode:
        // on any capture/replay error, disable and fall through to eager.
        #[cfg(feature = "cuda")]
        if !adapter_active {
            if let Some((ref kv_cache, meta)) = paged_attn_meta {
                match self.try_cuda_prefill_graph_forward(
                    &input_ids,
                    &seqlen_offsets,
                    &context_lens,
                    kv_cache,
                    meta,
                    &flash_meta,
                ) {
                    Ok(Some(logits)) => {
                        return if return_raw_logits {
                            Ok(ForwardInputsResult::RawLogits { logits })
                        } else {
                            Ok(ForwardInputsResult::CausalGeneration { logits })
                        };
                    }
                    Ok(None) => {}
                    Err(err) => self.disable_cuda_prefill_graph(&err),
                }
            }
        }
        // Count actual single-token eager forwards, not prefill.
        #[cfg(feature = "cuda")]
        if input_ids.dims().len() == 2 && input_ids.dims()[1] == 1 {
            if let Ok(mut state) = self.cuda_decode_graph.lock() {
                state.eager_steps += 1;
            }
        }
        let logits = match self.model {
            Model::Llama(ref model) => {
                model.forward(&input_ids, &seqlen_offsets, context_lens, paged_attn_meta)?
            }
            Model::Phi2(ref model) => {
                model.forward(&input_ids, &seqlen_offsets, context_lens, paged_attn_meta)?
            }
            Model::XLoraLlama(ref model) => model.forward(
                &input_ids,
                input_ids_full.as_ref().unwrap_or(&input_ids),
                &seqlen_offsets,
                seqlen_offsets_full.as_ref().unwrap_or(&seqlen_offsets),
                self.no_kv_cache,
                &self.non_granular_state,
                context_lens,
                &flash_meta,
                flash_meta_full.as_ref().unwrap_or(&flash_meta),
            )?,
            Model::Phi3(ref model) => {
                model.forward(&input_ids, &seqlen_offsets, paged_attn_meta)?
            }
            Model::XLoraPhi3(ref model) => model.forward(
                &input_ids,
                input_ids_full.as_ref().unwrap_or(&input_ids),
                &seqlen_offsets,
                seqlen_offsets_full.as_ref().unwrap_or(&seqlen_offsets),
                self.no_kv_cache,
                &self.non_granular_state,
                context_lens,
                &flash_meta,
                flash_meta_full.as_ref().unwrap_or(&flash_meta),
            )?,
            Model::Gemma(ref model) => {
                model.forward(&input_ids, &seqlen_offsets, context_lens, paged_attn_meta)?
            }
            Model::MiniMax(ref model) => {
                model.forward(&input_ids, &seqlen_offsets, context_lens, paged_attn_meta)?
            }
            Model::Starcoder2(ref model) => {
                model.forward(&input_ids, &seqlen_offsets, paged_attn_meta)?
            }
            Model::Qwen(ref model) => {
                model.forward(&input_ids, &seqlen_offsets, context_lens, paged_attn_meta)?
            }
            Model::Qwen3(ref model) => model.forward(
                &input_ids,
                &seqlen_offsets,
                context_lens,
                &flash_meta,
                paged_attn_meta,
            )?,
            Model::Qwen3MoE(ref model) => {
                model.forward(&input_ids, &seqlen_offsets, context_lens, paged_attn_meta)?
            }
            Model::Qwen35(ref model) => {
                model.forward(&input_ids, &seqlen_offsets, context_lens, paged_attn_meta)?
            }
            Model::Zen6(ref model) => model.forward_with_batch_memory_adapters_and_latent_edits(
                &input_ids,
                &prior,
                &seqlen_offsets,
                context_lens,
                paged_attn_meta,
                &memory_scopes,
                &memory_snapshots,
                &passes,
                &adapter_skus,
                &latent_edits,
                &latent_edit_recorders,
            )?,
            Model::Qwen3Next(ref model) => {
                model.forward(&input_ids, &seqlen_offsets, context_lens, paged_attn_meta)?
            }
            Model::Deepseek2(ref model) => {
                model.forward(&input_ids, &seqlen_offsets, context_lens, paged_attn_meta)?
            }
            Model::Deepseek4(ref model) => {
                model.forward(&input_ids, &seqlen_offsets, context_lens, paged_attn_meta)?
            }
            Model::GptOss(ref model) => {
                model.forward(&input_ids, &seqlen_offsets, context_lens, paged_attn_meta)?
            }
            Model::Glm4Moe(ref model) => {
                model.forward(&input_ids, &seqlen_offsets, context_lens, paged_attn_meta)?
            }
        };
        if return_raw_logits {
            Ok(ForwardInputsResult::RawLogits { logits })
        } else {
            Ok(ForwardInputsResult::CausalGeneration { logits })
        }
    }
    fn memory_overlay_snapshot(
        &self,
    ) -> hanzo_ml::Result<Option<Arc<crate::memory::OverlaySnapshot>>> {
        match self.model {
            Model::Zen6(ref model) => model.memory_overlay_snapshot(),
            _ => Ok(None),
        }
    }
    fn memory_overlay_handle(&self) -> Option<crate::memory::LiveMemoryOverlayHandle> {
        match self.model {
            Model::Zen6(ref model) => model.memory_overlay_handle(),
            _ => None,
        }
    }
    fn register_switch_linear_adapter(
        &mut self,
        spec: crate::models::zen7_adapters::SwitchLinearAdapterSpec,
    ) -> anyhow::Result<()> {
        match self.model {
            Model::Zen6(ref mut model) => model.register_switch_linear_adapter(spec),
            _ => anyhow::bail!(
                "GGUF model `{}` does not support SwitchLinear MoE LoRA adapters",
                self.name()
            ),
        }
    }
    fn has_switch_linear_adapter(&self, sku: &str) -> bool {
        match self.model {
            Model::Zen6(ref model) => model.has_switch_linear_adapter(sku),
            _ => false,
        }
    }
    fn register_compressed_delta_bundle(
        &mut self,
        spec: crate::models::zen7_adapters::CompressedDeltaSpec,
    ) -> anyhow::Result<()> {
        match self.model {
            Model::Zen6(ref mut model) => model.register_compressed_delta_bundle(spec),
            _ => anyhow::bail!(
                "GGUF model `{}` does not support CompressedDeltaBundle dense residuals",
                self.name()
            ),
        }
    }
    fn unmount_compressed_delta_bundle(&mut self, sku: &str) -> bool {
        match self.model {
            Model::Zen6(ref mut model) => model.unmount_compressed_delta_bundle(sku),
            _ => false,
        }
    }
    fn has_compressed_delta_bundle(&self, sku: &str) -> bool {
        match self.model {
            Model::Zen6(ref model) => model.has_compressed_delta_bundle(sku),
            _ => false,
        }
    }
    fn compressed_delta_resident_bytes(&self) -> usize {
        match self.model {
            Model::Zen6(ref model) => model.compressed_delta_resident_bytes(),
            _ => 0,
        }
    }
    fn compile_tier2_alphaedit(
        &self,
        spec: &crate::models::zen7_tier2::InProcessTier2CompileSpec,
    ) -> anyhow::Result<crate::models::zen7_tier2::Tier2AlphaEditReport> {
        match self.model {
            Model::Zen6(ref model) => {
                crate::models::zen7_tier2::compile_tier2_in_process_with_template(
                    model,
                    &self.tokenizer,
                    Some(self.chat_template.as_ref()),
                    spec,
                )
                .map_err(|e| anyhow::anyhow!("GGUF in-process Tier 2 AlphaEdit failed: {e}"))
            }
            _ => anyhow::bail!(
                "GGUF model `{}` does not support in-process Tier 2 AlphaEdit compilation",
                self.name()
            ),
        }
    }
    fn evaluate_tier2_delta(
        &self,
        spec: &crate::models::zen7_tier2::Tier2DeltaEvalSpec,
    ) -> anyhow::Result<crate::models::zen7_tier2::Tier2DeltaEvalReport> {
        match self.model {
            Model::Zen6(ref model) => crate::models::zen7_tier2::evaluate_tier2_delta_in_process(
                model,
                &self.tokenizer,
                Some(self.chat_template.as_ref()),
                spec,
            )
            .map_err(|e| anyhow::anyhow!("GGUF in-process Tier 2 delta evaluation failed: {e}")),
            _ => anyhow::bail!(
                "GGUF model `{}` does not support in-process Tier 2 delta evaluation",
                self.name()
            ),
        }
    }
    fn compressed_delta_cache_tag(&self, sku: Option<&str>) -> Option<String> {
        match self.model {
            Model::Zen6(ref model) => model.compressed_delta_cache_tag(sku),
            _ => None,
        }
    }
    fn has_active_speculative_proposer(&self) -> bool {
        self.draft_proposer.is_some()
    }

    fn drafter(&self) -> Option<crate::speculative::SpeculativeAttachInfo> {
        self.drafter.clone()
    }

    fn take_forward_step_telemetry(&self) -> crate::sequence::ForwardStepTelemetry {
        self.forward_telemetry.take()
    }

    fn indexer_budget(&self) -> Option<usize> {
        match self.model {
            Model::Zen6(ref model) => Some(model.indexer_budget),
            _ => None,
        }
    }

    fn recurrence(&self) -> Option<crate::recurrence::Limits> {
        match self.model {
            Model::Zen6(ref model) => model.recurrence_limits(),
            _ => None,
        }
    }

    fn recurrence_trained_passes(&self) -> Option<usize> {
        match self.model {
            Model::Zen6(ref model) => model.recurrence_trained_passes(),
            _ => None,
        }
    }

    fn recurrence_span_layers(&self) -> Option<usize> {
        match self.model {
            Model::Zen6(ref model) => model.recurrence_span_layers(),
            _ => None,
        }
    }

    fn recurrence_abandon_layer(&self, keep_passes: usize) -> Option<usize> {
        match self.model {
            Model::Zen6(ref model) => model.recurrence_abandon_layer(keep_passes),
            _ => None,
        }
    }

    fn recurrence_required_recurrent_pools(&self, passes: usize) -> Option<usize> {
        match self.model {
            Model::Zen6(ref model) => model.recurrence_required_recurrent_pools(passes),
            _ => None,
        }
    }

    fn latent_edit_capabilities(&self) -> crate::latent_edit::LatentEditCapabilities {
        match self.model {
            Model::Zen6(ref model) => model.latent_edit_capabilities(),
            _ => crate::latent_edit::LatentEditCapabilities::unsupported(
                self.name(),
                crate::recurrence::device_backend_name(&self.device()),
                "native request-scoped latent editing is currently supported on Zen6/Zen7 models",
            ),
        }
    }

    fn note_forward_sequences(&self, seq_ids: &[usize]) {
        let paused = !seq_ids.is_empty()
            && self.draft_proposer.as_ref().is_some_and(|p| {
                seq_ids.len() > crate::speculative::guard::LATENCY_BATCH_MAX
                    || seq_ids.iter().all(|id| p.is_paused_for_seq(Some(*id)))
            });
        match self.model {
            Model::Qwen35(ref model) => {
                model.spec_capture.note_forward(seq_ids);
                model.spec_capture.set_forward_paused(paused);
            }
            Model::Zen6(ref model) => {
                model.note_forward(seq_ids);
                model.spec_capture.note_forward(seq_ids);
                model.spec_capture.set_forward_paused(paused);
            }
            _ => {}
        }
    }

    fn attach_speculative(
        &mut self,
        config: crate::speculative::SpeculativeConfig,
    ) -> Result<(), hanzo_ml::Error> {
        self.measured
            .attach_drafter(&config)
            .map_err(|e| hanzo_ml::Error::msg(e.to_string()))?;
        match self.model {
            Model::Qwen35(ref model) => model.set_store_spec(false),
            Model::Zen6(ref model) => model.detach_mtp(),
            _ => {}
        }
        match config {
            crate::speculative::SpeculativeConfig::Off => Ok(()),
            crate::speculative::SpeculativeConfig::Dspark { .. } => {
                hanzo_ml::bail!(
                    "DSpark speculative decoding targets the safetensors (normal) Qwen3 pipeline, not GGUF."
                );
            }
            crate::speculative::SpeculativeConfig::Dflash { path, block_size } => {
                if self.metadata.cache_engine.is_none() {
                    hanzo_ml::bail!(
                        "DFlash 2 requires PagedAttention: rejected drafts are rewound through the paged cache."
                    );
                }
                let (device, heads, spec_capture) = match self.model {
                    Model::Qwen35(ref model) => {
                        (&model.device, model.shared_heads(), &model.spec_capture)
                    }
                    Model::Zen6(ref model) => {
                        (&model.device, model.shared_heads(), &model.spec_capture)
                    }
                    _ => {
                        hanzo_ml::bail!(
                            "DFlash 2 reads the target's layer hiddens and decodes through its embedding and output head; among GGUF models only Qwen3.5 and Zen 7 lend them."
                        );
                    }
                };
                let proposer = crate::models::qwen3_dflash::DFlash2Proposer::from_checkpoint(
                    std::path::Path::new(&path),
                    block_size,
                    device,
                    heads,
                )?;
                spec_capture.request(proposer.capture_request());
                let info = crate::speculative::SpeculativeAttachInfo::dflash(proposer.block_size());
                crate::speculative::logging::log_attach(&info);
                self.drafter = Some(info);
                self.draft_proposer = Some(Box::new(proposer));
                Ok(())
            }
            crate::speculative::SpeculativeConfig::PromptLookup {
                ngram_min,
                ngram_max,
                gamma,
            } => {
                let proposer =
                    crate::speculative::PromptLookupProposer::new(ngram_min, ngram_max, gamma)?;
                let info = crate::speculative::SpeculativeAttachInfo::prompt_lookup(
                    ngram_min, ngram_max, gamma,
                );
                crate::speculative::logging::log_attach(&info);
                self.drafter = Some(info);
                self.draft_proposer = Some(Box::new(proposer));
                Ok(())
            }
            crate::speculative::SpeculativeConfig::DraftModel { draft, gamma } => {
                if self.metadata.cache_engine.is_none() {
                    hanzo_ml::bail!(
                        "draft-model speculative decoding currently requires PagedAttention for this pipeline."
                    );
                }
                {
                    let target_tok = self.tokenizer().ok_or_else(|| {
                        hanzo_ml::Error::msg(
                            "target pipeline has no tokenizer for speculative decoding",
                        )
                    })?;
                    let draft_guard = draft.try_lock().map_err(|_| {
                        hanzo_ml::Error::msg("draft pipeline is not exclusively owned")
                    })?;
                    let draft_tok = draft_guard.tokenizer().ok_or_else(|| {
                        hanzo_ml::Error::msg(
                            "draft pipeline has no tokenizer for speculative decoding",
                        )
                    })?;
                    if target_tok.get_vocab(true) != draft_tok.get_vocab(true) {
                        hanzo_ml::bail!(
                            "target and draft tokenizer vocabularies differ; classic speculative decoding requires identical tokenizers."
                        );
                    }
                }
                let proposer = crate::speculative::DraftModelProposer::new(draft, gamma)?;
                let info = crate::speculative::SpeculativeAttachInfo::draft_model(gamma);
                crate::speculative::logging::log_attach(&info);
                self.drafter = Some(info);
                self.draft_proposer = Some(Box::new(proposer));
                Ok(())
            }
            crate::speculative::SpeculativeConfig::Mtp(mtp_config) => {
                // Self-speculative MTP: the model provides its OWN draft head. This is
                // the ONE seam — the pipeline asks the model for its SelfSpeculative
                // capability and never names an architecture. A model without an MTP
                // head is reported honestly instead of silently unsupported.
                if self.metadata.cache_engine.is_none() {
                    hanzo_ml::bail!(
                        "MTP speculative decoding requires PagedAttention: rejected drafts are rewound through the paged cache."
                    );
                }
                // `self` names the head inside the file this model was read from, which is where
                // Qwen3.5 keeps it; a path names a head in another file, as GLM-5.2 keeps it.
                let mtp_config = if mtp_config.model == "self" {
                    let own = self.weight_files.first().ok_or_else(|| {
                        hanzo_ml::Error::msg(
                            "`--mtp-model self` needs the GGUF this model was read from, and none was recorded",
                        )
                    })?;
                    crate::speculative::MtpConfig::new(
                        own.to_string_lossy().into_owned(),
                        mtp_config.n_predict,
                    )
                    .with_lookup(mtp_config.lookup)
                    .with_sa_bypass_threshold(mtp_config.sa_bypass_threshold)
                    .with_adaptive_guard(mtp_config.adaptive_guard)
                } else {
                    mtp_config
                };
                let proposer = self
                    .model
                    .as_self_speculative()
                    .ok_or_else(|| {
                        hanzo_ml::Error::msg(
                            "this model has no MTP head for self-speculative decoding",
                        )
                    })?
                    .mtp_proposer(&mtp_config)?;
                let info = crate::speculative::SpeculativeAttachInfo::mtp(
                    mtp_config.model.clone(),
                    proposer.proposal_len(),
                );
                crate::speculative::logging::log_attach(&info);
                self.drafter = Some(info);
                self.draft_proposer = Some(proposer);
                Ok(())
            }
        }
    }

    fn retain_speculative_seqs(&mut self, live: &[usize]) {
        if let Some(proposer) = self.draft_proposer.as_mut() {
            proposer.retain_seqs(live);
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn try_sample_speculative_causal_gen(
        &mut self,
        seqs: &mut [&mut Sequence],
        logits: &[Tensor],
        prefix_cacher: &mut PrefixCacheManagerV2,
        disable_eos_stop: bool,
        rng: Arc<std::sync::Mutex<Isaac64Rng>>,
        metadata: Option<crate::pipeline::text_models_inputs_processor::PagedAttentionMeta>,
    ) -> Result<bool, hanzo_ml::Error> {
        if self.draft_proposer.is_none() {
            crate::speculative::driver::clear_staged_speculative_tokens(seqs);
            return Ok(false);
        }

        let general_metadata = self.get_metadata();
        if let Some(cache_engine) = general_metadata.cache_engine.as_ref() {
            let Some(metadata) = metadata else {
                crate::speculative::driver::clear_staged_speculative_tokens(seqs);
                return Ok(false);
            };
            let cache = crate::speculative::cache::PagedSpeculativeCacheAccess::new(
                &metadata,
                cache_engine,
                self.cache(),
            );
            return crate::speculative::driver::try_sample_speculative_causal_gen(
                self,
                seqs,
                logits,
                prefix_cacher,
                disable_eos_stop,
                rng,
                &cache,
            )
            .await;
        }

        // Non-paged path: drive the SAME generic loop over the normal KV backend.
        // Extract the shared cache handle first so the model borrow is dropped before
        // the &mut-self driver call. DeepSeek-V4 / GLM-5.2 (`nextn` MTP) read a
        // per-model max_seq_len; every other normal-cache model (e.g. a quantized
        // qwen2/qwen3 running prompt-lookup on CPU) uses the generic cache handle.
        let normal_cache = match self.model {
            Model::Deepseek4(ref model) => {
                model.normal_cache_arc().map(|arc| (arc, model.max_seq_len))
            }
            Model::Deepseek2(ref model) => {
                model.normal_cache_arc().map(|arc| (arc, model.max_seq_len))
            }
            _ => self
                .cache()
                .normal_arc()
                .map(|arc| (arc, general_metadata.max_seq_len)),
        };
        if let Some((cache_arc, max_seq_len)) = normal_cache {
            let cache = crate::speculative::cache::NormalSpeculativeCacheAccess::new(
                cache_arc,
                max_seq_len,
            );
            return crate::speculative::driver::try_sample_speculative_causal_gen(
                self,
                seqs,
                logits,
                prefix_cacher,
                disable_eos_stop,
                rng,
                &cache,
            )
            .await;
        }

        crate::speculative::driver::clear_staged_speculative_tokens(seqs);
        Ok(false)
    }

    async fn sample_causal_gen(
        &self,
        seqs: &mut [&mut Sequence],
        logits: Vec<Tensor>,
        prefix_cacher: &mut PrefixCacheManagerV2,
        disable_eos_stop: bool,
        rng: Arc<std::sync::Mutex<Isaac64Rng>>,
    ) -> Result<(), hanzo_ml::Error> {
        sample_and_add_toks(self, seqs, logits, prefix_cacher, disable_eos_stop, rng).await
    }
    fn category(&self) -> ModelCategory {
        ModelCategory::Text
    }
}

impl crate::speculative::driver::SpeculativePipelineExt for GGUFPipeline {
    fn has_speculative_proposer(&self) -> bool {
        self.draft_proposer.is_some()
    }

    fn speculative_proposal_len(&self) -> Option<usize> {
        self.draft_proposer.as_ref().map(|p| p.proposal_len())
    }

    fn speculative_target_hiddens(
        &self,
        rows: &[(usize, usize)],
    ) -> hanzo_ml::Result<Option<Tensor>> {
        if !self.draft_needs_target_hiddens() || rows.is_empty() {
            return Ok(None);
        }
        // Qwen3.5 and Qwen3.8-Flash-Next stash the position of each row beside its hidden state;
        // the head needs both, so the anchors are filled from the same rows in the same pass.
        let stash = match self.model {
            Model::Qwen35(ref model) => Some(
                model
                    .last_spec()
                    .map(|(hidden, positions)| (hidden, positions, model.mtp_anchors())),
            ),
            Model::Zen6(ref model) => Some(model.last_spec()),
            _ => None,
        };
        if let Some(stash) = stash {
            let Some((hidden, positions, anchors)) = stash else {
                return Ok(None);
            };
            return crate::models::qwen3_5_mtp::anchor_rows(&hidden, &positions, rows, &anchors)
                .map(Some);
        }
        let hidden = match self.model {
            Model::Deepseek4(ref model) => model.last_spec_hidden(),
            // GLM-5.2 (`glm-dsa`) loads as Deepseek2; same MTP spec-hidden stash.
            Model::Deepseek2(ref model) => model.last_spec_hidden(),
            _ => return Ok(None),
        };
        let Some(hidden) = hidden else {
            return Ok(None);
        };
        // The forward stashed the per-row post-norm hidden ([batch, rows, H], aligned
        // with the extract_logits rows). Gather the (seq, row) the driver asked for
        // (row = accepted_drafts, the position to draft from) → [n, 1, H].
        let mut gathered = Vec::with_capacity(rows.len());
        for &(b, r) in rows {
            let h = match hidden.dims().len() {
                3 => hidden.narrow(0, b, 1)?.narrow(1, r, 1)?,
                2 => hidden.narrow(0, r, 1)?.unsqueeze(0)?,
                _ => hanzo_ml::bail!("unexpected speculative hidden shape {:?}", hidden.dims()),
            };
            gathered.push(h);
        }
        Ok(Some(Tensor::cat(&gathered, 0)?))
    }

    fn speculative_target_hidden_layers(
        &self,
        rows: &[(usize, usize)],
    ) -> hanzo_ml::Result<Option<crate::speculative::HiddenWindow>> {
        if rows.is_empty() {
            return Ok(None);
        }
        match self.model {
            Model::Qwen35(ref model) => Ok(model.spec_capture.hiddens()),
            Model::Zen6(ref model) => Ok(model.spec_capture.hiddens()),
            _ => Ok(None),
        }
    }

    fn speculative_propose(
        &mut self,
        ctx: crate::speculative::SpeculativeProposeBatchCtx<'_>,
    ) -> hanzo_ml::Result<Option<crate::speculative::SpeculativeProposalBatch>> {
        match self.draft_proposer.as_mut() {
            Some(proposer) => Ok(Some(proposer.propose(ctx, None)?)),
            None => Ok(None),
        }
    }

    fn build_speculative_verify_inputs(
        &self,
        input_meta: crate::pipeline::text_models_inputs_processor::InputMetadata,
        prior: Vec<Vec<u32>>,
    ) -> hanzo_ml::Result<Box<dyn Any>> {
        let snap = self.memory_overlay_snapshot()?;
        Ok(Box::new(ModelInputs {
            input_ids: input_meta.input,
            input_ids_full: None,
            prior,
            seqlen_offsets: input_meta.positions,
            seqlen_offsets_full: None,
            context_lens: input_meta.context_lens,
            position_ids: input_meta.position_ids,
            paged_attn_meta: input_meta.paged_attn_meta,
            flash_meta: input_meta.flash_meta,
            flash_meta_full: None,
            memory_snapshots: vec![snap],
            memory_scopes: vec![crate::memory::RequestMemoryScope::none()],
            passes: Vec::new(),
            adapter_skus: Vec::new(),
            latent_edits: Vec::new(),
            latent_edit_recorders: Vec::new(),
        }))
    }
}

// TODO
impl AnyMoePipelineMixin for GGUFPipeline {}
