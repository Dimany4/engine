use either::Either;
use hanzo_audio::AudioInput;
use hanzo_quant::IsqType;
use indexmap::IndexMap;
#[cfg(feature = "pyo3_macros")]
use pyo3::{pyclass, pymethods};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::VideoInput;

use crate::{
    response::Response, sampler::SamplingParams, tools::ToolChoice, AgentPermission,
    AgentToolApprovalHandler, CodeExecutionPermission, CustomLogitsProcessor,
    DiffusionGenerationParams, Tool,
};
use std::{fmt::Debug, path::PathBuf, sync::Arc};
use tokio::sync::mpsc::Sender;

pub type LlguidanceGrammar = llguidance::api::TopLevelGrammar;

#[derive(Clone, Serialize, Deserialize)]
/// Control the constraint with llguidance.
pub enum Constraint {
    Regex(String),
    Lark(String),
    JsonSchema(serde_json::Value),
    Llguidance(LlguidanceGrammar),
    None,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
#[cfg_attr(feature = "pyo3_macros", pyo3::pyclass(eq, eq_int))]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
/// Image generation response format
pub enum ImageGenerationResponseFormat {
    Url,
    B64Json,
}

pub type MessageContent = Either<String, Vec<IndexMap<String, Value>>>;

/// Reasoning effort level for models that support it (e.g., GPT-OSS with Harmony format).
/// Controls the depth of reasoning/analysis in the model's response.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq, Default)]
#[cfg_attr(feature = "pyo3_macros", pyo3::pyclass(eq, eq_int))]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
#[serde(rename_all = "lowercase")]
pub enum ReasoningEffort {
    /// Minimal reasoning, faster responses
    Low,
    /// Balanced reasoning depth
    #[default]
    Medium,
    /// High reasoning depth (`high` on Zen 7 / gpt-oss; `xhigh` only on templates lacking `high`)
    High,
    /// Extreme reasoning depth (`xhigh` on templates that name it, `high` elsewhere)
    XHigh,
}

impl ReasoningEffort {
    /// Convert to string representation for chat template
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::XHigh => "xhigh",
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
/// Message or messages for a [`Request`].
pub enum RequestMessage {
    Chat {
        messages: Vec<IndexMap<String, MessageContent>>,
        enable_thinking: Option<bool>,
        /// Reasoning effort level for Harmony-format models
        reasoning_effort: Option<ReasoningEffort>,
        /// Whether the template keeps earlier turns' reasoning; `None` keeps its default.
        preserve_thinking: Option<bool>,
    },
    Completion {
        text: String,
        echo_prompt: bool,
        best_of: Option<usize>,
    },
    CompletionTokens(Vec<u32>),
    MultimodalChat {
        #[serde(skip)] // TODO
        images: Vec<image::DynamicImage>,
        #[serde(skip)] // TODO
        audios: Vec<AudioInput>,
        #[serde(skip)]
        videos: Vec<VideoInput>,
        messages: Vec<IndexMap<String, MessageContent>>,
        enable_thinking: Option<bool>,
        /// Reasoning effort level for Harmony-format models
        reasoning_effort: Option<ReasoningEffort>,
        /// Whether the template keeps earlier turns' reasoning; `None` keeps its default.
        preserve_thinking: Option<bool>,
    },
    ImageGeneration {
        prompt: String,
        format: ImageGenerationResponseFormat,
        generation_params: DiffusionGenerationParams,
        save_file: Option<PathBuf>,
    },
    SpeechGeneration {
        prompt: String,
    },
    AudioTranscription {
        #[serde(skip)]
        audio: AudioInput,
        /// Optional teacher-forced output language (e.g. `"Chinese"`); `None` auto-detects.
        language: Option<String>,
    },
    Animation {
        #[serde(skip)]
        frames: Vec<image::DynamicImage>,
        #[serde(skip)]
        pcm: Arc<Vec<f32>>,
        sample_rate: usize,
        kind: crate::diffusion_models::animation::VisualKind,
        fps: f64,
    },
    Embedding {
        prompt: String,
    },
    EmbeddingTokens {
        prompt: Vec<u32>,
    },
    EmbeddingImage {
        #[serde(skip)]
        images: Vec<image::DynamicImage>,
    },
}

fn default_responder<T>() -> Sender<T> {
    let (sender, _) = tokio::sync::mpsc::channel(1);
    sender
}

#[cfg_attr(feature = "pyo3_macros", pyo3::pyclass(eq, eq_int))]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Default)]
pub enum SearchContextSize {
    #[serde(rename = "low")]
    Low,
    #[default]
    #[serde(rename = "medium")]
    Medium,
    #[serde(rename = "high")]
    High,
}

#[cfg_attr(feature = "pyo3_macros", pyclass(eq))]
#[cfg_attr(feature = "pyo3_macros", pyo3(get_all))]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ApproximateUserLocation {
    pub city: String,
    pub country: String,
    pub region: String,
    pub timezone: String,
}

#[cfg(feature = "pyo3_macros")]
#[pymethods]
impl ApproximateUserLocation {
    #[new]
    fn py_new(city: String, country: String, region: String, timezone: String) -> Self {
        Self {
            city,
            country,
            region,
            timezone,
        }
    }
}

#[cfg_attr(feature = "pyo3_macros", pyclass(eq))]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type")]
pub enum WebSearchUserLocation {
    #[serde(rename = "approximate")]
    Approximate {
        approximate: ApproximateUserLocation,
    },
}

#[cfg(feature = "pyo3_macros")]
#[pymethods]
impl WebSearchUserLocation {
    #[staticmethod]
    fn approximate(approximate: ApproximateUserLocation) -> Self {
        Self::Approximate { approximate }
    }
}

#[cfg_attr(feature = "pyo3_macros", pyclass(eq))]
#[cfg_attr(feature = "pyo3_macros", pyo3(get_all))]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Default)]
pub struct WebSearchOptions {
    pub search_context_size: Option<SearchContextSize>,
    pub user_location: Option<WebSearchUserLocation>,
    /// Override the description for the search tool.
    pub search_description: Option<String>,
    /// Override the description for the extraction tool.
    pub extract_description: Option<String>,
}

#[cfg(feature = "pyo3_macros")]
#[pymethods]
impl WebSearchOptions {
    #[new]
    #[pyo3(signature = (
        search_context_size = None,
        user_location = None,
        search_description = None,
        extract_description = None,
    ))]
    fn py_new(
        search_context_size: Option<SearchContextSize>,
        user_location: Option<WebSearchUserLocation>,
        search_description: Option<String>,
        extract_description: Option<String>,
    ) -> Self {
        Self {
            search_context_size,
            user_location,
            search_description,
            extract_description,
        }
    }
}

#[derive(Clone, Serialize, Deserialize)]
/// A normal request request to the `Hanzo`.
/// - `messages`: Messages for the request
/// - `sampling_params`: Sampling parameters for generation
/// - `response`: Object to send the result through
/// - `return_logprobs`: Whether to return logprobs
/// - `is_streaming`: Control whether the request is streaming, if so chunk responses will be sent
/// - `id`: Request ID
/// - `constraint`: Constraint to use during generation
/// - `suffix`: Suffix to add
/// - `tools`: Tools available in this request
/// - `tool_choice`: Choice of tools
/// - `logits_processors`: Custom logits processors. Order of application:
///     1) Apply penalties from `sampling_params`
///     2) Apply these custom logits processors sequentially
///     3) Apply temperature and softmax
///     4) Sample the next token (topk, topp, minp, etc)
/// - `return_raw_logits`: Return raw logits.
/// - `truncate_sequence`: Whether to truncate the prompt if it exceeds the model's maximum context length.
pub struct NormalRequest {
    pub messages: RequestMessage,
    pub sampling_params: SamplingParams,
    #[serde(default = "default_responder")]
    #[serde(skip)]
    pub response: Sender<Response>,
    pub return_logprobs: bool,
    pub is_streaming: bool,
    pub id: usize,
    pub constraint: Constraint,
    pub suffix: Option<String>,
    pub tools: Option<Vec<Tool>>,
    pub tool_choice: Option<ToolChoice>,
    #[serde(skip)]
    pub logits_processors: Option<Vec<Arc<dyn CustomLogitsProcessor>>>,
    pub return_raw_logits: bool,
    pub web_search_options: Option<WebSearchOptions>,
    /// When true, registered code-execution tools are injected and the agentic loop runs.
    #[serde(default)]
    pub enable_code_execution: bool,
    #[serde(default)]
    pub code_execution_permission: Option<CodeExecutionPermission>,
    #[serde(skip)]
    pub code_execution_approval_notifier: Option<Arc<hanzo_llm_mcp::CodeExecutionApprovalNotifier>>,
    #[serde(default)]
    pub agent_permission: Option<AgentPermission>,
    #[serde(skip)]
    pub agent_approval_handler: Option<AgentToolApprovalHandler>,
    #[serde(skip)]
    pub agent_approval_notifier: Option<Arc<hanzo_llm_mcp::AgentToolApprovalNotifier>>,
    pub max_tool_rounds: Option<usize>,
    /// URL to POST `{"name": ..., "arguments": ...}` to when no server-side callback is registered. Expects `{"content": "..."}` back.
    pub tool_dispatch_url: Option<String>,
    pub model_id: Option<String>,
    #[serde(default)]
    pub truncate_sequence: bool,
    /// Persistent agentic state. If `None`, a new session is created and the ID is returned in the response.
    #[serde(default)]
    pub session_id: Option<String>,
    /// Required output files. The runtime asks the model to produce them and surfaces a `File` (or error placeholder) for each.
    #[serde(default)]
    pub files: Option<Vec<crate::files::RequestedFile>>,
    /// Prefix-cache partition. Only requests with an equal salt reuse each other's cached KV; the
    /// server sets it from the caller's tenant so one tenant's prompt never decodes against another's.
    #[serde(default)]
    pub cache_salt: Option<String>,
    /// Authorized programmable memory bank namespaces derived from the authenticated caller
    /// principal (e.g. `x-org-id`). When `None`, the engine fails closed to `["public"]` unless
    /// `HANZO_MEMORY_ALLOW_UNSCOPED=1` is explicitly configured for a dedicated single-tenant host.
    #[serde(default)]
    pub memory_namespaces: Option<Vec<String>>,
    /// Optional per-request allowlist of mounted `.hmem` bank IDs (`bank_id` or `namespace/bank_id`).
    /// When `Some`, ONLY the listed banks (also authorized by `memory_namespaces`) may activate
    /// for this request via `RequestMemoryScope`.
    #[serde(default)]
    pub memory_banks: Option<Vec<String>>,
    /// Only the serving layer can attach a validated history.
    #[serde(skip)]
    pub session_memory: Option<crate::memory::session::History>,
    /// Passes of a looped model's span: 1, 2, 3 or `auto`. `None` takes the server default.
    #[serde(default)]
    pub passes: Option<crate::recurrence::Passes>,
    /// Validated request-scoped activation/latent edit plan (`hanzoai/engine#311`).
    /// Pinned only to this request's sequence(s) and automatically discarded on completion,
    /// cancellation, or failure.
    #[serde(default, skip)]
    pub latent_edit: Option<Arc<crate::latent_edit::LatentEditPlan>>,
    /// Optional per-request inference policy overrides (`loop_passes`, `early_halt_rms`,
    /// `qsa_top_k`, `router_temp`, `effort_gate`). `None` runs the default engine hot path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inference_policy: Option<crate::policy::InferencePolicy>,
}

impl NormalRequest {
    pub fn new_simple(
        messages: RequestMessage,
        sampling_params: SamplingParams,
        response: Sender<Response>,
        id: usize,
        tools: Option<Vec<Tool>>,
        tool_choice: Option<ToolChoice>,
    ) -> Self {
        Self {
            messages,
            sampling_params,
            response,
            id,
            tools,
            tool_choice,
            return_logprobs: false,
            is_streaming: false,
            constraint: Constraint::None,
            suffix: None,
            logits_processors: None,
            return_raw_logits: false,
            web_search_options: None,
            enable_code_execution: false,
            code_execution_permission: None,
            code_execution_approval_notifier: None,
            agent_permission: None,
            agent_approval_handler: None,
            agent_approval_notifier: None,
            max_tool_rounds: None,
            tool_dispatch_url: None,
            model_id: None,
            truncate_sequence: false,
            session_id: None,
            files: None,
            cache_salt: None,
            memory_namespaces: None,
            memory_banks: None,
            passes: None,
            session_memory: None,
            latent_edit: None,
            inference_policy: None,
        }
    }
}

#[derive(Clone, Serialize, Deserialize)]
/// Request to tokenize some messages or some text.
/// - `add_generation_prompt` is only applicable if chat messages are provided and not a raw string.
pub struct TokenizationRequest {
    pub text: Either<Vec<IndexMap<String, MessageContent>>, String>,
    pub tools: Option<Vec<Tool>>,
    pub add_generation_prompt: bool,
    pub add_special_tokens: bool,
    pub enable_thinking: Option<bool>,
    pub reasoning_effort: Option<ReasoningEffort>,
    pub preserve_thinking: Option<bool>,
    #[serde(default = "default_responder")]
    #[serde(skip)]
    pub response: Sender<anyhow::Result<Vec<u32>>>,
}

#[derive(Clone, Serialize, Deserialize)]
/// Request to detokenize some text.
pub struct DetokenizationRequest {
    pub tokens: Vec<u32>,
    pub skip_special_tokens: bool,
    #[serde(default = "default_responder")]
    #[serde(skip)]
    pub response: Sender<anyhow::Result<String>>,
}

#[derive(Clone, Serialize, Deserialize)]
/// A request to the Engine, encapsulating the various parameters as well as
/// the `mpsc` response `Sender` used to return the [`Response`].
pub enum Request {
    Normal(Box<NormalRequest>),
    ReIsq(IsqType),
    Tokenize(TokenizationRequest),
    Detokenize(DetokenizationRequest),
    // Sending a terminate request causes the `run` function to return to the thread created in `Hanzo::new`,
    // and then Engine will be dropped.
    Terminate,
    TerminateAllSeqsNextStep,
}

impl Debug for Request {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Request::Normal(boxed_req) => {
                let NormalRequest {
                    messages,
                    sampling_params,
                    is_streaming,
                    id,
                    ..
                } = &**boxed_req;
                write!(
                    f,
                    "Request {id} {{ messages: `{messages:?}`, sampling_params: {sampling_params:?}, is_streaming: {is_streaming}}}",
                )
            }
            Request::ReIsq(tp) => {
                write!(f, "Re ISQ Request {tp:?}",)
            }
            Request::Tokenize(req) => {
                write!(f, "Tokenization Request {:?}", req.text)
            }
            Request::Detokenize(req) => {
                write!(f, "Tokenization Request {:?}", req.tokens)
            }
            Request::Terminate => write!(f, "Termination Request"),
            Request::TerminateAllSeqsNextStep => write!(f, "Terminate All Seqs Next Step"),
        }
    }
}
