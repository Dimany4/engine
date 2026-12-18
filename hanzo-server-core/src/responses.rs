//! ## Responses API functionality and route handlers.
//!
//! This module implements the OpenResponses API specification.
//! See: <https://www.openresponses.org/>

use std::{
    pin::Pin,
    task::Poll,
    time::{SystemTime, UNIX_EPOCH},
};

use anyhow::Result;
use axum::{
    extract::{rejection::JsonRejection, Json, Path, State},
    http::{self, StatusCode},
    response::{
        sse::{Event, KeepAliveStream},
        IntoResponse, Sse,
    },
    Extension,
};
use either::Either;
use hanzo_engine::{ChatCompletionResponse, Hanzo, Request, Response};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::sync::mpsc::{Receiver, Sender};
use utoipa::{
    openapi::{schema::SchemaType, ArrayBuilder, ObjectBuilder, OneOfBuilder, RefOr, Schema, Type},
    PartialSchema, ToSchema,
};
use uuid::Uuid;

use crate::{
    background_tasks::get_background_task_manager,
    cached_responses::get_response_cache,
    chat_completion::parse_request as parse_chat_request,
    completion_core::{
        error_response, handle_completion_error, handle_request_error, BaseCompletionResponder,
    },
    controls,
    defaults::Defaults,
    error::ApiError,
    handler_core::{
        create_response_channel, send_request_with_model, ErrorToResponse, JsonError,
        ModelErrorMessage,
    },
    openai::{ChatCompletionRequest, Message, MessageContent, StreamOptions, ToolCall},
    responses_types::{
        content::OutputContent,
        enums::{ItemStatus, ResponseStatus},
        events::StreamingState,
        items::{InputItem, MessageContentParam, OutputItem},
        resource::{ResponseError, ResponseResource, ResponseUsage},
    },
    shape::{self, FirstCall, Framing},
    streaming::{keep_alive, DoneState},
    types::{ExtractedState, OnDoneCallback, SharedState},
    util::sanitize_error_message,
};

/// Input type for OpenResponses API requests
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(untagged)]
pub enum OpenResponsesInput {
    /// Simple string input
    Text(String),
    /// Array of input items (OpenResponses format)
    Items(Vec<InputItem>),
}

impl PartialSchema for OpenResponsesInput {
    fn schema() -> RefOr<Schema> {
        RefOr::T(Schema::OneOf(
            OneOfBuilder::new()
                .item(Schema::Object(
                    ObjectBuilder::new()
                        .schema_type(SchemaType::Type(Type::String))
                        .description(Some("Simple text input"))
                        .build(),
                ))
                .item(Schema::Array(
                    ArrayBuilder::new()
                        .items(InputItem::schema())
                        .description(Some("Array of input items (OpenResponses format)"))
                        .build(),
                ))
                .build(),
        ))
    }
}

impl ToSchema for OpenResponsesInput {
    fn schemas(
        schemas: &mut Vec<(
            String,
            utoipa::openapi::RefOr<utoipa::openapi::schema::Schema>,
        )>,
    ) {
        schemas.push((
            OpenResponsesInput::name().into(),
            OpenResponsesInput::schema(),
        ));
    }
}

impl OpenResponsesInput {
    /// Convert to Either for internal processing
    pub fn into_either(self) -> Either<Vec<Message>, String> {
        match self {
            OpenResponsesInput::Text(s) => Either::Right(s),
            OpenResponsesInput::Items(items) => {
                let messages = convert_input_items_to_messages(items);
                Either::Left(messages)
            }
        }
    }
}

/// Convert InputItem types to legacy Message format.
///
/// This function handles multimodal content including text, images, audio, and files.
fn convert_input_items_to_messages(items: Vec<InputItem>) -> Vec<Message> {
    use crate::responses_types::content::NormalizedInputContent;
    use crate::responses_types::items::TaggedInputItem;

    let mut messages = Vec::new();

    for item in items {
        // Normalize to TaggedInputItem for uniform processing
        match item.into_tagged() {
            TaggedInputItem::Message(msg_param) => {
                let content = match msg_param.content {
                    MessageContentParam::Text(text) => Some(MessageContent::from_text(text)),
                    MessageContentParam::Parts(parts) => {
                        // Handle multimodal content parts
                        let mut content_parts = Vec::new();
                        let mut has_non_text_content = false;

                        for part in parts {
                            // Normalize the content part to handle both OpenAI and OpenResponses formats
                            match part.into_normalized() {
                                NormalizedInputContent::Text { text } => {
                                    content_parts.push(MessageContent::text_part(text));
                                }
                                NormalizedInputContent::Image {
                                    image_url,
                                    image_data,
                                    detail,
                                } => {
                                    has_non_text_content = true;
                                    // Prefer image_url over image_data
                                    let url = if let Some(url) = image_url {
                                        url
                                    } else if let Some(data) = image_data {
                                        // Convert base64 data to data URL
                                        format!("data:image/png;base64,{}", data)
                                    } else {
                                        continue; // Skip if no image source
                                    };

                                    let image_part = if let Some(detail_level) = detail {
                                        let detail_str = match detail_level {
                                            crate::responses_types::enums::ImageDetail::Auto => {
                                                "auto"
                                            }
                                            crate::responses_types::enums::ImageDetail::Low => {
                                                "low"
                                            }
                                            crate::responses_types::enums::ImageDetail::High => {
                                                "high"
                                            }
                                        };
                                        MessageContent::image_url_part_with_detail(
                                            url,
                                            detail_str.to_string(),
                                        )
                                    } else {
                                        MessageContent::image_url_part(url)
                                    };
                                    content_parts.push(image_part);
                                }
                                NormalizedInputContent::Audio { data, format } => {
                                    has_non_text_content = true;
                                    // Convert audio to data URL format
                                    let mime_type = match format.as_str() {
                                        "wav" => "audio/wav",
                                        "mp3" => "audio/mpeg",
                                        "flac" => "audio/flac",
                                        "ogg" => "audio/ogg",
                                        _ => "audio/wav", // Default to wav
                                    };
                                    let audio_url = format!("data:{};base64,{}", mime_type, data);
                                    // Audio is represented as a special content part
                                    // Note: Not all models support audio input
                                    let mut audio_part = std::collections::HashMap::new();
                                    audio_part.insert(
                                        "type".to_string(),
                                        crate::openai::MessageInnerContent(Either::Left(
                                            "input_audio".to_string(),
                                        )),
                                    );
                                    let mut audio_obj = std::collections::HashMap::new();
                                    audio_obj.insert("data".to_string(), data);
                                    audio_obj.insert("format".to_string(), format);
                                    audio_part.insert(
                                        "input_audio".to_string(),
                                        crate::openai::MessageInnerContent(Either::Right(
                                            audio_obj,
                                        )),
                                    );
                                    content_parts.push(audio_part);
                                    // Also add as text reference for models that don't support audio
                                    content_parts.push(MessageContent::text_part(format!(
                                        "[Audio content: {}]",
                                        audio_url
                                    )));
                                }
                                NormalizedInputContent::File {
                                    file_id,
                                    file_data,
                                    filename,
                                } => {
                                    has_non_text_content = true;
                                    // Files are typically handled as text descriptions or references
                                    let file_ref = if let Some(id) = file_id {
                                        format!("[File reference: {}]", id)
                                    } else if let Some(data) = file_data {
                                        let name =
                                            filename.unwrap_or_else(|| "unnamed_file".to_string());
                                        format!(
                                            "[File: {} (base64 data: {} bytes)]",
                                            name,
                                            data.len()
                                        )
                                    } else if let Some(name) = filename {
                                        format!("[File: {}]", name)
                                    } else {
                                        "[File reference]".to_string()
                                    };
                                    content_parts.push(MessageContent::text_part(file_ref));
                                }
                            }
                        }

                        if content_parts.is_empty() {
                            Some(MessageContent::from_text(String::new()))
                        } else if !has_non_text_content {
                            let texts: Vec<&str> = content_parts
                                .iter()
                                .filter_map(|part| match part.get("text").map(|v| &**v) {
                                    Some(Either::Left(s)) => Some(s.as_str()),
                                    _ => None,
                                })
                                .collect();
                            if texts.len() == content_parts.len() {
                                Some(MessageContent::from_text(texts.join("\n")))
                            } else {
                                Some(MessageContent::from_parts(content_parts))
                            }
                        } else {
                            Some(MessageContent::from_parts(content_parts))
                        }
                    }
                };

                messages.push(Message {
                    content,
                    role: msg_param.role,
                    name: msg_param.name,
                    tool_calls: None,
                    tool_call_id: None,
                    reasoning_content: None,
                });
            }
            TaggedInputItem::ItemReference { id: _ }
            | TaggedInputItem::Reasoning { .. }
            | TaggedInputItem::Ignored => {
                // Non-message metadata/reference items are omitted from chat history.
            }
            TaggedInputItem::FunctionCall {
                call_id,
                name,
                arguments,
            } => {
                // Convert to assistant message with tool_calls
                messages.push(Message {
                    content: None,
                    role: "assistant".to_string(),
                    name: None,
                    tool_calls: Some(vec![ToolCall {
                        id: Some(call_id),
                        tp: hanzo_engine::ToolType::Function,
                        function: crate::openai::FunctionCalled { name, arguments },
                    }]),
                    tool_call_id: None,
                    reasoning_content: None,
                });
            }
            TaggedInputItem::CustomToolCall {
                call_id,
                name,
                input,
            } => {
                let arguments = if serde_json::from_str::<Value>(&input)
                    .map(|v| v.is_object())
                    .unwrap_or(false)
                {
                    input
                } else {
                    serde_json::json!({ "input": input }).to_string()
                };
                messages.push(Message {
                    content: None,
                    role: "assistant".to_string(),
                    name: None,
                    tool_calls: Some(vec![ToolCall {
                        id: Some(call_id),
                        tp: hanzo_engine::ToolType::Function,
                        function: crate::openai::FunctionCalled { name, arguments },
                    }]),
                    tool_call_id: None,
                    reasoning_content: None,
                });
            }
            TaggedInputItem::FunctionCallOutput { call_id, output }
            | TaggedInputItem::CustomToolCallOutput { call_id, output } => {
                // Convert to tool message
                messages.push(Message {
                    content: Some(MessageContent::from_text(output.to_text())),
                    role: "tool".to_string(),
                    name: None,
                    tool_calls: None,
                    tool_call_id: call_id,
                    reasoning_content: None,
                });
            }
        }
    }

    messages
}

/// Reasoning configuration for models that support extended thinking. It folds into the chat
/// controls the way chat's `reasoning` does.
#[derive(Debug, Clone, Deserialize, Serialize, ToSchema)]
pub struct ReasoningConfig {
    /// `minimal`, `low`, `medium`, `high`, `xhigh`, or `none` (thinking off)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub effort: Option<String>,
    /// Most tokens the think block may take
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<i64>,
    /// Whether the reply thinks
    #[serde(skip_serializing_if = "Option::is_none")]
    pub enabled: Option<bool>,
    /// Whether to generate a summary of reasoning
    #[serde(skip_serializing_if = "Option::is_none")]
    pub summary: Option<ReasoningSummary>,
}

/// Reasoning summary configuration
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, ToSchema)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningSummary {
    /// Generate a concise summary
    Concise,
    /// Generate a detailed summary
    Detailed,
    /// Auto-select summary level
    Auto,
}

/// Text output configuration
#[derive(Debug, Clone, Deserialize, Serialize, ToSchema)]
pub struct TextConfig {
    /// Format for text output
    #[serde(skip_serializing_if = "Option::is_none")]
    pub format: Option<TextFormat>,
}

/// Text format configuration
#[derive(Debug, Clone, Deserialize, Serialize, ToSchema)]
#[serde(tag = "type")]
pub enum TextFormat {
    /// Plain text output
    #[serde(rename = "text")]
    Text,
    /// JSON output with optional schema
    #[serde(rename = "json_schema")]
    JsonSchema {
        /// Name for the schema
        name: String,
        /// JSON Schema definition
        #[serde(skip_serializing_if = "Option::is_none")]
        schema: Option<Value>,
        /// Whether to use strict schema validation
        #[serde(skip_serializing_if = "Option::is_none")]
        strict: Option<bool>,
    },
    /// JSON object output
    #[serde(rename = "json_object")]
    JsonObject,
}

/// Request context carrying parameters to echo back in the response.
///
/// This struct captures relevant request parameters that should be
/// echoed back in the ResponseResource per the OpenResponses spec.
#[derive(Debug, Clone, Default)]
pub struct RequestContext {
    /// Tool definitions from the request
    pub tools: Option<Vec<hanzo_engine::Tool>>,
    /// Tool choice configuration from the request
    pub tool_choice: Option<hanzo_engine::ToolChoice>,
    /// Whether parallel tool calls are enabled
    pub parallel_tool_calls: Option<bool>,
    /// Text configuration from the request
    pub text: Option<TextConfig>,
    /// Temperature from the request
    pub temperature: Option<f64>,
    /// Top-p from the request
    pub top_p: Option<f64>,
    /// Presence penalty from the request
    pub presence_penalty: Option<f32>,
    /// Frequency penalty from the request
    pub frequency_penalty: Option<f32>,
    /// Top logprobs from the request
    pub top_logprobs: Option<usize>,
    /// Max output tokens from the request
    pub max_output_tokens: Option<usize>,
    /// Max tool calls from the request (even if unsupported)
    pub max_tool_calls: Option<usize>,
    /// Whether to store the response
    pub store: Option<bool>,
    /// Whether request runs in background
    pub background: Option<bool>,
}

/// Include options for response content.
///
/// This enum specifies additional content to include in the response.
/// By default, certain content may be omitted for efficiency.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum IncludeOption {
    /// Include file search results (not currently supported by hanzo)
    #[serde(rename = "file_search_call.results")]
    FileSearchCallResults,
    /// Include message input image URLs in the response
    #[serde(rename = "message.input_image.image_url")]
    MessageInputImageUrl,
    /// Include computer call output image URLs (not currently supported by hanzo)
    #[serde(rename = "computer_call_output.output.image_url")]
    ComputerCallOutputImageUrl,
    /// Include reasoning encrypted content
    #[serde(rename = "reasoning.encrypted_content")]
    ReasoningEncryptedContent,
}

/// Configuration for what to include in the response
#[derive(Debug, Clone, Default)]
pub struct IncludeConfig {
    /// The raw include options from the request
    pub options: Vec<IncludeOption>,
}

impl IncludeConfig {
    /// Create a new IncludeConfig from the request options
    pub fn new(options: Option<Vec<IncludeOption>>) -> Self {
        Self {
            options: options.unwrap_or_default(),
        }
    }

    /// Check if a specific option is included
    pub fn has(&self, option: &IncludeOption) -> bool {
        self.options.contains(option)
    }

    /// Check if reasoning content should be included
    pub fn include_reasoning(&self) -> bool {
        // Reasoning is included by default unless explicitly filtered
        // The ReasoningEncryptedContent option is for encrypted reasoning,
        // which we don't support - regular reasoning is always included
        true
    }
}

/// Accept Responses-API tools in either the flat shape ({type,name,parameters,...})
/// the OpenAI Responses API (and codex/hanzo-dev) sends, or the chat shape
/// ({type,function:{...}}). Flat function tools are nested so they deserialize into
/// the engine's chat-style `Tool`.
fn deserialize_responses_tools<'de, D>(
    deserializer: D,
) -> Result<Option<Vec<hanzo_engine::Tool>>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let raw: Option<Vec<Value>> = Option::deserialize(deserializer)?;
    let Some(items) = raw else {
        return Ok(None);
    };
    let mut tools = Vec::with_capacity(items.len());
    for item in items {
        // The engine only models function tools. codex/hanzo-dev also send other
        // Responses tool types (e.g. "namespace" for code-mode grouping); skip any
        // non-function type, and silently drop anything that still won't deserialize,
        // so a rich client tool set never 422s the request.
        let ty = item
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or("function");
        if ty != "function" {
            continue;
        }
        let normalized = match item {
            Value::Object(mut obj) if !obj.contains_key("function") => {
                obj.remove("type");
                let mut wrapper = serde_json::Map::new();
                wrapper.insert("type".to_string(), Value::String("function".to_string()));
                wrapper.insert("function".to_string(), Value::Object(obj));
                Value::Object(wrapper)
            }
            other => other,
        };
        if let Ok(tool) = serde_json::from_value(normalized) {
            tools.push(tool);
        }
    }
    Ok(Some(tools))
}

/// OpenResponses API create request
#[derive(Debug, Clone, Deserialize, Serialize, ToSchema)]
pub struct OpenResponsesCreateRequest {
    // ===== Core OpenResponses Fields =====
    /// The model to use for this request
    #[serde(default = "default_model")]
    pub model: String,

    /// The input for the response - can be a string or array of input items
    pub input: OpenResponsesInput,

    /// Additional instructions that guide the model's behavior
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instructions: Option<String>,

    /// ID of a previous response for multi-turn conversations
    #[serde(skip_serializing_if = "Option::is_none")]
    pub previous_response_id: Option<String>,

    /// Whether to stream the response using server-sent events
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream: Option<bool>,

    /// Stream options for controlling streaming behavior
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream_options: Option<StreamOptions>,

    /// Whether to run the request in background (async)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub background: Option<bool>,

    /// Whether to store the response for later retrieval
    #[serde(skip_serializing_if = "Option::is_none")]
    pub store: Option<bool>,

    /// User-provided metadata (up to 16 key-value pairs)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metadata: Option<Value>,

    /// Specifies additional content to include in the response
    #[serde(skip_serializing_if = "Option::is_none")]
    pub include: Option<Vec<IncludeOption>>,

    // ===== Generation Parameters =====
    /// Maximum number of output tokens to generate, reasoning included. `max_tokens` and
    /// `max_completion_tokens` are the same budget; 0 means the server's default.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_output_tokens: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_completion_tokens: Option<i64>,

    /// Temperature for sampling (0-2)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,

    /// Top-p (nucleus) sampling parameter (0-1)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,

    /// Presence penalty (-2.0 to 2.0)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub presence_penalty: Option<f32>,

    /// Frequency penalty (-2.0 to 2.0)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frequency_penalty: Option<f32>,

    /// Number of top log probabilities to return
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_logprobs: Option<usize>,

    // ===== Tool Calling =====
    /// Tool definitions available for the model to call
    #[serde(
        skip_serializing_if = "Option::is_none",
        default,
        deserialize_with = "deserialize_responses_tools"
    )]
    pub tools: Option<Vec<hanzo_engine::Tool>>,

    /// Controls how the model uses tools; the flat `{"type":"function","name":X}` is accepted.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[schema(value_type = Option<hanzo_engine::ToolChoice>)]
    pub tool_choice: Option<Value>,

    /// Whether to allow parallel tool calls: `false` keeps only the first call.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parallel_tool_calls: Option<bool>,

    /// Maximum number of tool calls allowed.
    ///
    /// NOTE: This parameter is not supported. Setting any value will return an error
    /// as hanzo does not support limiting the number of tool calls.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tool_calls: Option<usize>,

    // ===== Reasoning =====
    /// Configuration for reasoning/thinking behavior
    #[serde(skip_serializing_if = "Option::is_none")]
    #[schema(value_type = Option<ReasoningConfig>)]
    pub reasoning: Option<Value>,

    /// Most tokens the think block may take (hanzo extension, as on chat)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_thinking_tokens: Option<i64>,

    /// Alias of `max_thinking_tokens`
    #[serde(skip_serializing_if = "Option::is_none")]
    #[schema(value_type = Option<i64>)]
    pub thinking_budget_tokens: Option<Value>,

    /// Alias of `max_thinking_tokens`
    #[serde(skip_serializing_if = "Option::is_none")]
    #[schema(value_type = Option<i64>)]
    pub thinking_budget: Option<Value>,

    /// Alias of `max_thinking_tokens`
    #[serde(skip_serializing_if = "Option::is_none")]
    #[schema(value_type = Option<i64>)]
    pub thinking_token_budget: Option<Value>,

    /// Anthropic's `{type, budget_tokens}`, or a bare effort level (as on chat)
    #[serde(skip_serializing_if = "Option::is_none")]
    #[schema(value_type = Option<Object>)]
    pub thinking: Option<Value>,

    /// `serial` decodes without the speculative drafter; the loaded drafter's name
    /// (`mtp`, `dflash`, `spec`) keeps it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub drafter: Option<String>,

    /// Seeds this request's sampling so it can be replayed (hanzo extension)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<i64>,

    // ===== Output Format =====
    /// Text output configuration
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text: Option<TextConfig>,

    /// Truncation strategy when input exceeds context window
    #[serde(skip_serializing_if = "Option::is_none")]
    pub truncation: Option<crate::responses_types::enums::TruncationStrategy>,

    // ===== hanzo Extensions (non-standard) =====
    /// Stop sequences to end generation
    #[serde(rename = "stop", skip_serializing_if = "Option::is_none")]
    pub stop_seqs: Option<crate::openai::StopTokens>,

    /// Response format (legacy, prefer `text` field)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub response_format: Option<crate::openai::ResponseFormat>,

    /// Logit bias for token manipulation
    #[serde(skip_serializing_if = "Option::is_none")]
    #[schema(value_type = Option<HashMap<String, f32>>)]
    pub logit_bias: Option<serde_json::Map<String, Value>>,

    /// Whether to return log probabilities
    #[serde(default)]
    pub logprobs: bool,

    /// Number of completions to generate
    #[serde(rename = "n", default = "default_1usize")]
    pub n_choices: usize,

    /// Repetition penalty (hanzo extension)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub repetition_penalty: Option<f32>,

    /// Top-k sampling (hanzo extension)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_k: Option<i64>,

    /// Grammar for constrained generation (hanzo extension)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub grammar: Option<crate::openai::Grammar>,

    /// Min-p sampling (hanzo extension)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_p: Option<f64>,

    /// DRY multiplier (hanzo extension)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dry_multiplier: Option<f32>,

    /// DRY base (hanzo extension)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dry_base: Option<f32>,

    /// DRY allowed length (hanzo extension)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dry_allowed_length: Option<usize>,

    /// DRY sequence breakers (hanzo extension)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dry_sequence_breakers: Option<Vec<String>>,

    /// Web search options (hanzo extension)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub web_search_options: Option<hanzo_engine::WebSearchOptions>,

    /// Recurrent span pass count (`1`, `2`, `3`, or `"auto"`) on looped Zen 7 models.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(value_type = Option<Object>)]
    pub passes: Option<hanzo_engine::recurrence::Passes>,

    /// Conservative selective adaptive recurrence policy (`L=1` default → gated `L=2`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(value_type = Option<Object>)]
    pub adaptive_recurrence: Option<crate::adaptive_inference::AdaptiveRecurrenceRequest>,

    /// Explicit execution mode capability request (`speculative`, `masked_diffusion`,
    /// `sparse_attention`) verified fail-closed before dispatch.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(value_type = Option<String>)]
    pub execution_mode: Option<crate::adaptive_inference::RequestedExecutionMode>,
}

fn default_model() -> String {
    "default".to_string()
}

fn default_1usize() -> usize {
    1
}

/// OpenResponses streaming event format
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type")]
pub enum OpenResponsesStreamEvent {
    /// Response created event
    #[serde(rename = "response.created")]
    ResponseCreated {
        sequence_number: u64,
        response: ResponseResource,
    },
    /// Response in progress event
    #[serde(rename = "response.in_progress")]
    ResponseInProgress {
        sequence_number: u64,
        response: ResponseResource,
    },
    /// Output item added event
    #[serde(rename = "response.output_item.added")]
    OutputItemAdded {
        sequence_number: u64,
        output_index: usize,
        item: OutputItem,
    },
    /// Content part added event
    #[serde(rename = "response.content_part.added")]
    ContentPartAdded {
        sequence_number: u64,
        output_index: usize,
        content_index: usize,
        part: OutputContent,
    },
    /// Text delta event
    #[serde(rename = "response.output_text.delta")]
    OutputTextDelta {
        sequence_number: u64,
        output_index: usize,
        content_index: usize,
        delta: String,
    },
    /// Content part done event
    #[serde(rename = "response.content_part.done")]
    ContentPartDone {
        sequence_number: u64,
        output_index: usize,
        content_index: usize,
        part: OutputContent,
    },
    /// Output item done event
    #[serde(rename = "response.output_item.done")]
    OutputItemDone {
        sequence_number: u64,
        output_index: usize,
        item: OutputItem,
    },
    /// Function call arguments delta
    #[serde(rename = "response.function_call_arguments.delta")]
    FunctionCallArgumentsDelta {
        sequence_number: u64,
        output_index: usize,
        call_id: String,
        delta: String,
    },
    /// Function call arguments done
    #[serde(rename = "response.function_call_arguments.done")]
    FunctionCallArgumentsDone {
        sequence_number: u64,
        output_index: usize,
        call_id: String,
        arguments: String,
    },
    /// Response completed event; `timings` sits beside `response`
    #[serde(rename = "response.completed")]
    ResponseCompleted {
        sequence_number: u64,
        response: ResponseResource,
        #[serde(skip_serializing_if = "Option::is_none")]
        timings: Option<Value>,
    },
    /// Response failed event
    #[serde(rename = "response.failed")]
    ResponseFailed {
        sequence_number: u64,
        response: ResponseResource,
    },
    /// Response incomplete event
    #[serde(rename = "response.incomplete")]
    ResponseIncomplete {
        sequence_number: u64,
        response: ResponseResource,
    },
    /// Error event
    #[serde(rename = "error")]
    Error {
        sequence_number: u64,
        error: ResponseError,
    },
}

/// OpenResponses streamer that emits proper event types
pub struct OpenResponsesStreamer {
    /// Receiver for responses from the core
    rx: Receiver<Response>,
    /// Done state
    done_state: DoneState,
    /// Shared state
    state: SharedState,
    /// Streaming state for tracking events
    streaming_state: StreamingState,
    /// Metadata from the request
    metadata: Option<Value>,
    /// Pending events to emit
    pending_events: Vec<OpenResponsesStreamEvent>,
    /// Accumulated text for the current output
    accumulated_text: String,
    /// Accumulated reasoning for the current output
    accumulated_reasoning: String,
    /// Accumulated completed function_call output items
    accumulated_tool_calls: Vec<OutputItem>,
    /// Stable message item id across output_item.added and output_item.done
    message_item_id: Option<String>,
    /// Whether content part has been added
    content_part_added: bool,
    /// Whether output item has been added
    output_item_added: bool,
    /// Store flag
    store: bool,
    /// The org the stored history belongs to
    owner: Option<String>,
    /// Conversation history for storage
    conversation_history: Option<Vec<Message>>,
    /// Callback when done
    on_done: Option<OnDoneCallback<OpenResponsesStreamEvent>>,
    /// Collected events for storage
    events: Vec<OpenResponsesStreamEvent>,
    /// Request context for echoing back request parameters
    request_context: RequestContext,
    /// Drops tool calls after the first when parallel calls are off
    first_call: FirstCall,
}

impl OpenResponsesStreamer {
    /// Create a new OpenResponses streamer
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        rx: Receiver<Response>,
        state: SharedState,
        response_id: String,
        model: String,
        metadata: Option<Value>,
        store: bool,
        conversation_history: Option<Vec<Message>>,
        request_context: RequestContext,
    ) -> Self {
        let created_at = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs();

        Self {
            rx,
            done_state: DoneState::Running,
            state,
            streaming_state: StreamingState::new(response_id, model, created_at),
            metadata,
            pending_events: Vec::new(),
            accumulated_text: String::new(),
            accumulated_reasoning: String::new(),
            accumulated_tool_calls: Vec::new(),
            message_item_id: None,
            content_part_added: false,
            output_item_added: false,
            store,
            owner: None,
            conversation_history,
            on_done: None,
            events: Vec::new(),
            first_call: FirstCall::new(request_context.parallel_tool_calls == Some(false)),
            request_context,
        }
    }

    /// Stores the conversation history as `owner`'s
    pub fn owned_by(mut self, owner: Option<String>) -> Self {
        self.owner = owner;
        self
    }

    /// Build initial response resource
    fn build_response_resource(&self, status: ResponseStatus) -> ResponseResource {
        let mut resource = ResponseResource::new(
            self.streaming_state.response_id.clone(),
            self.streaming_state.model.clone(),
            self.streaming_state.created_at,
        );
        resource.status = status;
        resource.metadata = self.metadata.clone();

        // Populate request parameters from context
        resource.tools = self.request_context.tools.clone();
        resource.tool_choice = self.request_context.tool_choice.clone();
        resource.parallel_tool_calls = self.request_context.parallel_tool_calls;
        resource.text = self.request_context.text.clone();
        resource.temperature = self.request_context.temperature;
        resource.top_p = self.request_context.top_p;
        resource.presence_penalty = self.request_context.presence_penalty;
        resource.frequency_penalty = self.request_context.frequency_penalty;
        resource.top_logprobs = self.request_context.top_logprobs;
        resource.max_output_tokens = self.request_context.max_output_tokens;
        resource.max_tool_calls = self.request_context.max_tool_calls;
        resource.store = self.request_context.store;
        resource.background = self.request_context.background;

        resource
    }

    /// Build current response resource with output
    fn build_current_response(&self, status: ResponseStatus) -> ResponseResource {
        let mut resource = self.build_response_resource(status);

        // Build output items from accumulated state
        if !self.accumulated_text.is_empty() {
            let content = vec![OutputContent::text(self.accumulated_text.clone())];
            let msg_id = self
                .message_item_id
                .clone()
                .unwrap_or_else(|| format!("msg_{}", Uuid::new_v4()));
            let item = OutputItem::message(
                msg_id,
                content,
                if status == ResponseStatus::Completed {
                    ItemStatus::Completed
                } else {
                    ItemStatus::InProgress
                },
            );
            resource.output.push(item);
            resource.output_text = Some(self.accumulated_text.clone());
        }
        resource.output.extend(self.accumulated_tool_calls.clone());

        // Include reasoning if available
        if !self.accumulated_reasoning.is_empty() {
            resource.reasoning = Some(self.accumulated_reasoning.clone());
        }

        resource
    }
}

impl futures::Stream for OpenResponsesStreamer {
    type Item = Result<Event, axum::Error>;

    fn poll_next(
        mut self: Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> Poll<Option<Self::Item>> {
        // Check for pending events first
        if !self.pending_events.is_empty() {
            let event = self.pending_events.remove(0);
            self.events.push(event.clone());
            return Poll::Ready(Some(
                Event::default()
                    .event(get_event_type(&event))
                    .json_data(event),
            ));
        }

        match self.done_state {
            DoneState::SendingDone => {
                self.done_state = DoneState::Done;
                return Poll::Ready(Some(Ok(Event::default().data("[DONE]"))));
            }
            DoneState::Done => {
                // Store conversation history if needed
                if self.store {
                    if let Some(history) = self.conversation_history.take() {
                        let cache = get_response_cache();
                        let mut history = history;

                        // Add assistant's response
                        if !self.accumulated_text.is_empty() {
                            history.push(Message {
                                content: Some(MessageContent::from_text(
                                    self.accumulated_text.clone(),
                                )),
                                role: "assistant".to_string(),
                                name: None,
                                tool_calls: None,
                                tool_call_id: None,
                                reasoning_content: None,
                            });
                        }

                        let _ = cache.store_conversation_history(
                            self.owner.as_deref(),
                            self.streaming_state.response_id.clone(),
                            history,
                        );
                    }
                }

                if let Some(on_done) = &self.on_done {
                    on_done(&self.events);
                }
                return Poll::Ready(None);
            }
            DoneState::Running => (),
        }

        // Emit response.created if not sent
        if !self.streaming_state.created_sent {
            self.streaming_state.created_sent = true;
            let seq = self.streaming_state.next_sequence_number();
            let response = self.build_response_resource(ResponseStatus::Queued);
            let event = OpenResponsesStreamEvent::ResponseCreated {
                sequence_number: seq,
                response,
            };
            self.events.push(event.clone());
            return Poll::Ready(Some(
                Event::default().event("response.created").json_data(event),
            ));
        }

        match self.rx.poll_recv(cx) {
            Poll::Ready(Some(resp)) => match resp {
                Response::ModelError(msg, _) => {
                    Hanzo::maybe_log_error(self.state.clone(), &ModelErrorMessage(msg.to_string()));

                    let seq = self.streaming_state.next_sequence_number();
                    let mut response = self.build_current_response(ResponseStatus::Failed);
                    response.error = Some(ResponseError::new("model_error", msg.to_string()));

                    let event = OpenResponsesStreamEvent::ResponseFailed {
                        sequence_number: seq,
                        response,
                    };

                    self.done_state = DoneState::SendingDone;
                    self.events.push(event.clone());
                    Poll::Ready(Some(
                        Event::default().event("response.failed").json_data(event),
                    ))
                }
                Response::ValidationError(e) => {
                    let seq = self.streaming_state.next_sequence_number();
                    let event = OpenResponsesStreamEvent::Error {
                        sequence_number: seq,
                        error: ResponseError::new(
                            "validation_error",
                            sanitize_error_message(e.as_ref()),
                        ),
                    };
                    self.done_state = DoneState::SendingDone;
                    self.events.push(event.clone());
                    Poll::Ready(Some(Event::default().event("error").json_data(event)))
                }
                Response::InternalError(e) => {
                    Hanzo::maybe_log_error(self.state.clone(), &*e);
                    let seq = self.streaming_state.next_sequence_number();
                    let event = OpenResponsesStreamEvent::Error {
                        sequence_number: seq,
                        error: ResponseError::new(
                            "internal_error",
                            sanitize_error_message(e.as_ref()),
                        ),
                    };
                    self.done_state = DoneState::SendingDone;
                    self.events.push(event.clone());
                    Poll::Ready(Some(Event::default().event("error").json_data(event)))
                }
                Response::Chunk(mut chat_chunk) => {
                    self.first_call.chunk(&mut chat_chunk);
                    let mut events_to_emit = Vec::new();

                    // Emit response.in_progress if not sent
                    if !self.streaming_state.in_progress_sent {
                        self.streaming_state.in_progress_sent = true;
                        let seq = self.streaming_state.next_sequence_number();
                        let response = self.build_response_resource(ResponseStatus::InProgress);
                        events_to_emit.push(OpenResponsesStreamEvent::ResponseInProgress {
                            sequence_number: seq,
                            response,
                        });
                    }

                    // Check if all choices are finished
                    let all_finished = chat_chunk.choices.iter().all(|c| c.finish_reason.is_some());

                    for choice in &chat_chunk.choices {
                        // Handle reasoning content
                        if let Some(reasoning) = &choice.delta.reasoning_content {
                            self.accumulated_reasoning.push_str(reasoning);
                        }

                        // Handle text content
                        if let Some(content) = &choice.delta.content {
                            // Emit output_item.added if not done
                            if !self.output_item_added {
                                self.output_item_added = true;
                                let seq = self.streaming_state.next_sequence_number();
                                let msg_id = format!("msg_{}", Uuid::new_v4());
                                self.message_item_id = Some(msg_id.clone());
                                let item =
                                    OutputItem::message(msg_id, vec![], ItemStatus::InProgress);
                                events_to_emit.push(OpenResponsesStreamEvent::OutputItemAdded {
                                    sequence_number: seq,
                                    output_index: 0,
                                    item,
                                });
                            }

                            // Emit content_part.added if not done
                            if !self.content_part_added {
                                self.content_part_added = true;
                                let seq = self.streaming_state.next_sequence_number();
                                let part = OutputContent::text(String::new());
                                events_to_emit.push(OpenResponsesStreamEvent::ContentPartAdded {
                                    sequence_number: seq,
                                    output_index: 0,
                                    content_index: 0,
                                    part,
                                });
                            }

                            // Accumulate text
                            self.accumulated_text.push_str(content);

                            // Emit text delta
                            let seq = self.streaming_state.next_sequence_number();
                            events_to_emit.push(OpenResponsesStreamEvent::OutputTextDelta {
                                sequence_number: seq,
                                output_index: 0,
                                content_index: 0,
                                delta: content.clone(),
                            });
                        }

                        // Handle tool calls
                        if let Some(tool_calls) = &choice.delta.tool_calls {
                            for tool_call in tool_calls {
                                let output_index = usize::from(self.output_item_added)
                                    + self.accumulated_tool_calls.len();
                                let fc_id = format!("fc_{}", Uuid::new_v4());
                                let seq = self.streaming_state.next_sequence_number();
                                events_to_emit.push(OpenResponsesStreamEvent::OutputItemAdded {
                                    sequence_number: seq,
                                    output_index,
                                    item: OutputItem::function_call(
                                        fc_id.clone(),
                                        tool_call.id.clone(),
                                        tool_call.function.name.clone(),
                                        String::new(),
                                        ItemStatus::InProgress,
                                    ),
                                });
                                let seq = self.streaming_state.next_sequence_number();
                                events_to_emit.push(
                                    OpenResponsesStreamEvent::FunctionCallArgumentsDelta {
                                        sequence_number: seq,
                                        output_index,
                                        call_id: tool_call.id.clone(),
                                        delta: tool_call.function.arguments.clone(),
                                    },
                                );
                                let seq = self.streaming_state.next_sequence_number();
                                events_to_emit.push(
                                    OpenResponsesStreamEvent::FunctionCallArgumentsDone {
                                        sequence_number: seq,
                                        output_index,
                                        call_id: tool_call.id.clone(),
                                        arguments: tool_call.function.arguments.clone(),
                                    },
                                );
                                let completed_item = OutputItem::function_call(
                                    fc_id,
                                    tool_call.id.clone(),
                                    tool_call.function.name.clone(),
                                    tool_call.function.arguments.clone(),
                                    ItemStatus::Completed,
                                );
                                self.accumulated_tool_calls.push(completed_item.clone());
                                let seq = self.streaming_state.next_sequence_number();
                                events_to_emit.push(OpenResponsesStreamEvent::OutputItemDone {
                                    sequence_number: seq,
                                    output_index,
                                    item: completed_item,
                                });
                            }
                        }
                    }

                    // If all finished, emit completion events
                    if all_finished {
                        // Emit content_part.done
                        if self.content_part_added {
                            let seq = self.streaming_state.next_sequence_number();
                            let part = OutputContent::text(self.accumulated_text.clone());
                            events_to_emit.push(OpenResponsesStreamEvent::ContentPartDone {
                                sequence_number: seq,
                                output_index: 0,
                                content_index: 0,
                                part,
                            });
                        }

                        // Emit output_item.done
                        if self.output_item_added {
                            let seq = self.streaming_state.next_sequence_number();
                            let content = vec![OutputContent::text(self.accumulated_text.clone())];
                            let msg_id = self
                                .message_item_id
                                .clone()
                                .unwrap_or_else(|| format!("msg_{}", Uuid::new_v4()));
                            let item = OutputItem::message(msg_id, content, ItemStatus::Completed);
                            events_to_emit.push(OpenResponsesStreamEvent::OutputItemDone {
                                sequence_number: seq,
                                output_index: 0,
                                item,
                            });
                        }

                        // Emit response.completed
                        let seq = self.streaming_state.next_sequence_number();
                        let mut response = self.build_current_response(ResponseStatus::Completed);
                        response.completed_at = Some(
                            SystemTime::now()
                                .duration_since(UNIX_EPOCH)
                                .unwrap()
                                .as_secs(),
                        );

                        // Add usage from chunk if available
                        if let Some(usage) = &chat_chunk.usage {
                            response.usage = Some(ResponseUsage::from_usage(usage));
                        }

                        events_to_emit.push(OpenResponsesStreamEvent::ResponseCompleted {
                            sequence_number: seq,
                            response,
                            timings: chat_chunk.usage.as_ref().map(shape::timings),
                        });

                        self.done_state = DoneState::SendingDone;
                    }

                    Hanzo::maybe_log_response(self.state.clone(), &chat_chunk);

                    // Return first event, queue the rest
                    if !events_to_emit.is_empty() {
                        let first_event = events_to_emit.remove(0);
                        self.pending_events.extend(events_to_emit);
                        self.events.push(first_event.clone());
                        Poll::Ready(Some(
                            Event::default()
                                .event(get_event_type(&first_event))
                                .json_data(first_event),
                        ))
                    } else {
                        Poll::Pending
                    }
                }
                Response::Done(chat_resp) => {
                    // Handle non-streaming completion through chunk path
                    // This shouldn't normally happen in streaming mode
                    let seq = self.streaming_state.next_sequence_number();
                    let response = chat_response_to_response_resource(
                        &chat_resp,
                        self.streaming_state.response_id.clone(),
                        self.metadata.clone(),
                        &self.request_context,
                    );
                    let event = OpenResponsesStreamEvent::ResponseCompleted {
                        sequence_number: seq,
                        response,
                        timings: None,
                    };
                    self.done_state = DoneState::SendingDone;
                    self.events.push(event.clone());
                    Poll::Ready(Some(
                        Event::default()
                            .event("response.completed")
                            .json_data(event),
                    ))
                }
                Response::AgenticToolCallProgress {
                    round,
                    tool_name,
                    phase,
                } => Poll::Ready(Some(
                    Event::default()
                        .event("agentic_tool_call_progress")
                        .json_data(crate::chat_completion::serialize_agentic_progress(
                            round, &tool_name, &phase,
                        )),
                )),
                Response::File(file) => Poll::Ready(Some(
                    Event::default().event("file_produced").json_data(file),
                )),
                _ => {
                    cx.waker().wake_by_ref();
                    Poll::Pending
                }
            },
            Poll::Ready(None) => Poll::Ready(None),
            Poll::Pending => Poll::Pending,
        }
    }
}

/// Get the event type string for an event
fn get_event_type(event: &OpenResponsesStreamEvent) -> &'static str {
    match event {
        OpenResponsesStreamEvent::ResponseCreated { .. } => "response.created",
        OpenResponsesStreamEvent::ResponseInProgress { .. } => "response.in_progress",
        OpenResponsesStreamEvent::OutputItemAdded { .. } => "response.output_item.added",
        OpenResponsesStreamEvent::ContentPartAdded { .. } => "response.content_part.added",
        OpenResponsesStreamEvent::OutputTextDelta { .. } => "response.output_text.delta",
        OpenResponsesStreamEvent::ContentPartDone { .. } => "response.content_part.done",
        OpenResponsesStreamEvent::OutputItemDone { .. } => "response.output_item.done",
        OpenResponsesStreamEvent::FunctionCallArgumentsDelta { .. } => {
            "response.function_call_arguments.delta"
        }
        OpenResponsesStreamEvent::FunctionCallArgumentsDone { .. } => {
            "response.function_call_arguments.done"
        }
        OpenResponsesStreamEvent::ResponseCompleted { .. } => "response.completed",
        OpenResponsesStreamEvent::ResponseFailed { .. } => "response.failed",
        OpenResponsesStreamEvent::ResponseIncomplete { .. } => "response.incomplete",
        OpenResponsesStreamEvent::Error { .. } => "error",
    }
}

/// Response responder types for OpenResponses API
pub type OpenResponsesResponder =
    BaseCompletionResponder<ResponseResource, KeepAliveStream<OpenResponsesStreamer>>;

impl IntoResponse for OpenResponsesResponder {
    /// Errors are OpenAI's envelope.
    fn into_response(self) -> axum::response::Response {
        match self {
            OpenResponsesResponder::Sse(s) => s.into_response(),
            OpenResponsesResponder::Json(s) => Json(s).into_response(),
            OpenResponsesResponder::InternalError(e) => {
                error_response(e.as_ref(), http::StatusCode::INTERNAL_SERVER_ERROR)
            }
            OpenResponsesResponder::ValidationError(e) => {
                error_response(e.as_ref(), http::StatusCode::BAD_REQUEST)
            }
            OpenResponsesResponder::ModelError(msg, response) => {
                crate::completion_core::model_error_response(&msg, serde_json::json!(response))
            }
        }
    }
}

/// Convert chat completion response to ResponseResource
fn chat_response_to_response_resource(
    chat_resp: &ChatCompletionResponse,
    request_id: String,
    metadata: Option<Value>,
    request_ctx: &RequestContext,
) -> ResponseResource {
    let created_at = chat_resp.created;
    let mut resource = ResponseResource::new(request_id, chat_resp.model.clone(), created_at);

    let mut output_items = Vec::new();
    let mut output_text_parts = Vec::new();
    let mut reasoning_parts = Vec::new();

    for choice in &chat_resp.choices {
        let mut content_items = Vec::new();

        // Handle text content
        if let Some(text) = &choice.message.content {
            output_text_parts.push(text.clone());
            content_items.push(OutputContent::text(text.clone()));
        }

        // Handle reasoning content
        if let Some(reasoning) = &choice.message.reasoning_content {
            reasoning_parts.push(reasoning.clone());
        }

        // Handle tool calls - convert to function_call output items
        if let Some(tool_calls) = &choice.message.tool_calls {
            for tool_call in tool_calls {
                let item = OutputItem::function_call(
                    format!("fc_{}", Uuid::new_v4()),
                    tool_call.id.clone(),
                    tool_call.function.name.clone(),
                    tool_call.function.arguments.clone(),
                    ItemStatus::Completed,
                );
                output_items.push(item);
            }
        }

        // Create message output item if there's content
        if !content_items.is_empty() {
            let item = OutputItem::message(
                format!("msg_{}", Uuid::new_v4()),
                content_items,
                ItemStatus::Completed,
            );
            output_items.push(item);
        }
    }

    resource.status = ResponseStatus::Completed;
    resource.output = output_items;
    resource.output_text = if output_text_parts.is_empty() {
        None
    } else {
        Some(output_text_parts.join(""))
    };
    resource.reasoning = if reasoning_parts.is_empty() {
        None
    } else {
        Some(reasoning_parts.join(""))
    };
    resource.usage = Some(ResponseUsage::from_usage(&chat_resp.usage));
    resource.timings = Some(shape::timings(&chat_resp.usage));
    resource.metadata = metadata;
    resource.completed_at = Some(
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs(),
    );

    // Populate request parameters from context
    resource.tools = request_ctx.tools.clone();
    resource.tool_choice = request_ctx.tool_choice.clone();
    resource.parallel_tool_calls = request_ctx.parallel_tool_calls;
    resource.text = request_ctx.text.clone();
    resource.temperature = request_ctx.temperature;
    resource.top_p = request_ctx.top_p;
    resource.presence_penalty = request_ctx.presence_penalty;
    resource.frequency_penalty = request_ctx.frequency_penalty;
    resource.top_logprobs = request_ctx.top_logprobs;
    resource.max_output_tokens = request_ctx.max_output_tokens;
    resource.max_tool_calls = request_ctx.max_tool_calls;
    resource.store = request_ctx.store;
    resource.background = request_ctx.background;

    resource
}

/// Parse OpenResponses request into internal format. The request folds into a chat request: the
/// three budget names fold, 0 means the default, the flat `tool_choice` is nested, and
/// `reasoning` and the thinking aliases fold as on chat.
async fn parse_openresponses_request(
    mut oairequest: OpenResponsesCreateRequest,
    state: SharedState,
    defaults: &Defaults,
    tx: Sender<Response>,
    org: Option<String>,
) -> Result<(
    Request,
    bool,
    Option<Vec<Message>>,
    IncludeConfig,
    RequestContext,
)> {
    let response_format = requested_response_format(&oairequest);
    // Validate unsupported parameters.
    // parallel_tool_calls is accepted (true/false/None) and echoed back; the engine
    // generates one sequence per turn, so the flag is advisory. Codex-family clients
    // send `false` by default, so rejecting it would lock them out of `/v1/responses`.

    // max_tool_calls: only `None` (unlimited) is supported
    if oairequest.max_tool_calls.is_some() {
        anyhow::bail!(
            "max_tool_calls is not supported. \
             hanzo does not currently support limiting the number of tool calls."
        );
    }

    let max_tokens = controls::fold_budget(&[
        ("max_output_tokens", oairequest.max_output_tokens),
        ("max_tokens", oairequest.max_tokens),
        ("max_completion_tokens", oairequest.max_completion_tokens),
    ])?
    .filter(|&budget| budget != 0);
    let max_tokens =
        controls::resolve_budget(max_tokens, defaults.max_tokens, defaults.max_tokens_cap)?;
    oairequest.tool_choice = oairequest
        .tool_choice
        .take()
        .map(controls::nest_tool_choice);

    // Build request context to echo back request parameters
    // Must capture these before consuming oairequest
    let request_context = RequestContext {
        tools: oairequest.tools.clone(),
        tool_choice: oairequest
            .tool_choice
            .clone()
            .and_then(|choice| serde_json::from_value(choice).ok()),
        parallel_tool_calls: oairequest.parallel_tool_calls,
        text: oairequest.text.clone(),
        temperature: oairequest.temperature,
        top_p: oairequest.top_p,
        presence_penalty: oairequest.presence_penalty,
        frequency_penalty: oairequest.frequency_penalty,
        top_logprobs: oairequest.top_logprobs,
        max_output_tokens: Some(max_tokens),
        max_tool_calls: oairequest.max_tool_calls,
        store: oairequest.store,
        background: oairequest.background,
    };

    // Extract include config before consuming oairequest
    let include_config = IncludeConfig::new(oairequest.include.clone());

    // If previous_response_id is provided, get the full conversation history from cache
    let previous_messages = if let Some(prev_id) = &oairequest.previous_response_id {
        let cache = get_response_cache();
        cache.get_conversation_history(org.as_deref(), prev_id)?
    } else {
        None
    };

    // Get messages from input field
    let messages = oairequest.input.into_either();

    // Build system message from instructions if provided
    let mut final_messages = Vec::new();
    if let Some(instructions) = &oairequest.instructions {
        final_messages.push(Message {
            content: Some(MessageContent::from_text(instructions.clone())),
            role: "system".to_string(),
            name: None,
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        });
    }

    // Add previous messages if available
    if let Some(prev_msgs) = previous_messages {
        final_messages.extend(prev_msgs);
    }

    // Add current messages
    match messages {
        Either::Left(msgs) => final_messages.extend(msgs),
        Either::Right(prompt) => {
            final_messages.push(Message {
                content: Some(MessageContent::from_text(prompt)),
                role: "user".to_string(),
                name: None,
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            });
        }
    }

    // Convert truncation enum to truncate_sequence bool
    let truncate_sequence = oairequest
        .truncation
        .map(|t| matches!(t, crate::responses_types::enums::TruncationStrategy::Auto));

    // Convert to ChatCompletionRequest
    let chat_request = ChatCompletionRequest {
        cache_salt: None,
        messages: Either::Left(final_messages.clone()),
        model: oairequest.model,
        logit_bias: oairequest.logit_bias,
        logprobs: oairequest.logprobs,
        top_logprobs: oairequest.top_logprobs,
        max_tokens: Some(max_tokens as i64),
        max_completion_tokens: None,
        max_output_tokens: None,
        n_choices: oairequest.n_choices,
        presence_penalty: oairequest.presence_penalty,
        frequency_penalty: oairequest.frequency_penalty,
        repetition_penalty: oairequest.repetition_penalty,
        stop_seqs: oairequest.stop_seqs,
        temperature: oairequest.temperature,
        top_p: oairequest.top_p,
        stream: oairequest.stream,
        stream_options: None,
        tools: oairequest.tools,
        tool_choice: oairequest.tool_choice,
        parallel_tool_calls: oairequest.parallel_tool_calls,
        response_format,
        web_search_options: oairequest.web_search_options,
        enable_code_execution: false,
        agent_permission: None,
        code_execution_permission: None,
        session_id: None,
        max_tool_rounds: None,
        top_k: oairequest.top_k,
        seed: oairequest.seed,
        drafter: oairequest.drafter,
        grammar: oairequest.grammar,
        min_p: oairequest.min_p,
        dry_multiplier: oairequest.dry_multiplier,
        dry_base: oairequest.dry_base,
        dry_allowed_length: oairequest.dry_allowed_length,
        dry_sequence_breakers: oairequest.dry_sequence_breakers,
        enable_thinking: None,
        truncate_sequence,
        passes: oairequest.passes,
        adaptive_recurrence: oairequest.adaptive_recurrence.clone(),
        execution_mode: oairequest.execution_mode,
        reasoning_effort: None,
        preserve_thinking: None,
        max_thinking_tokens: oairequest.max_thinking_tokens,
        thinking_budget_tokens: oairequest.thinking_budget_tokens,
        thinking_budget: oairequest.thinking_budget,
        thinking_token_budget: oairequest.thinking_token_budget,
        reasoning: oairequest.reasoning,
        thinking: oairequest.thinking,
        chat_template_kwargs: None,
        files: None,
    };

    let (mut request, is_streaming) =
        parse_chat_request(chat_request, state, defaults, tx, None, None, None).await?;
    crate::tenant::partition_for_org(&mut request, org.as_deref(), None);
    Ok((
        request,
        is_streaming,
        Some(final_messages),
        include_config,
        request_context,
    ))
}

fn requested_response_format(
    request: &OpenResponsesCreateRequest,
) -> Option<crate::openai::ResponseFormat> {
    // Convert OpenResponses `text` field to `response_format`, falling back to legacy field
    if let Some(text_config) = request.text.as_ref() {
        text_config.format.clone().map(|fmt| match fmt {
            TextFormat::Text => crate::openai::ResponseFormat::Text,
            TextFormat::JsonSchema {
                name,
                schema,
                strict: _,
            } => crate::openai::ResponseFormat::JsonSchema {
                json_schema: crate::openai::JsonSchemaResponseFormat {
                    name,
                    schema: schema.unwrap_or(serde_json::Value::Object(Default::default())),
                },
            },
            TextFormat::JsonObject => crate::openai::ResponseFormat::JsonObject,
        })
    } else {
        request.response_format.clone()
    }
}

fn validate_adaptive_route(
    request: &OpenResponsesCreateRequest,
    has_config: bool,
) -> Result<(), String> {
    if !has_config
        && (request.passes.is_some()
            || request.adaptive_recurrence.is_some()
            || request.execution_mode.is_some())
    {
        return Err(
            "Model capabilities are unavailable for the requested execution options".into(),
        );
    }
    if request.adaptive_recurrence.is_some() && request.background.unwrap_or(false) {
        return Err("adaptive_recurrence requires background=false".into());
    }
    Ok(())
}

/// Create response endpoint - OpenResponses API
#[utoipa::path(
    post,
    tag = "Hanzo",
    path = "/v1/responses",
    request_body = OpenResponsesCreateRequest,
    responses((status = 200, description = "Response created"))
)]
pub async fn create_response(
    State(state): ExtractedState,
    Extension(defaults): Extension<Defaults>,
    headers: http::HeaderMap,
    body: Result<Json<OpenResponsesCreateRequest>, JsonRejection>,
) -> axum::response::Response {
    let headers = crate::tenant::sanitize_ingress_headers(&headers);
    let org = crate::tenant::org(&headers);
    let oairequest = match body {
        Ok(Json(oairequest)) => oairequest,
        Err(rejection) => {
            return OpenResponsesResponder::ValidationError(Box::new(ApiError::from(rejection)))
                .into_response()
        }
    };
    let (tx, rx) = create_response_channel(None);
    let request_id = format!("resp_{}", Uuid::new_v4());
    let metadata = oairequest.metadata.clone();
    let store = oairequest.store.unwrap_or(true);
    let background = oairequest.background.unwrap_or(false);

    // Extract requested model_id and authorize via shared fail-closed project dispatch.
    let requested_model_id = if oairequest.model == "default" {
        None
    } else {
        Some(oairequest.model.clone())
    };
    let dispatch = match crate::learning::resolve_and_authorize_inference_dispatch(
        &headers,
        requested_model_id.as_deref(),
    ) {
        Ok(dispatch) => dispatch,
        Err((status, body)) => return (status, body).into_response(),
    };
    let model_id = dispatch.effective_model_id.clone();
    let is_streaming_req = oairequest.stream.unwrap_or(false);

    // Fail-closed capability admission for `passes`, `adaptive_recurrence`, and `execution_mode`
    // matching `/v1/chat/completions` semantics before any inference work is scheduled.
    let model_cfg = state.config(model_id.as_deref()).ok();
    if let Err(msg) = validate_adaptive_route(&oairequest, model_cfg.is_some()) {
        return OpenResponsesResponder::ValidationError(Box::new(ApiError::new(
            axum::http::StatusCode::BAD_REQUEST,
            msg,
        )))
        .into_response();
    }
    if let Some(ref cfg) = model_cfg {
        if let Err(msg) = crate::adaptive_inference::validate_execution_capabilities(
            model_id.as_deref().unwrap_or("default"),
            cfg,
            oairequest.passes,
            oairequest.adaptive_recurrence.as_ref(),
            oairequest.execution_mode,
            is_streaming_req,
        ) {
            return OpenResponsesResponder::ValidationError(Box::new(ApiError::new(
                axum::http::StatusCode::BAD_REQUEST,
                msg,
            )))
            .into_response();
        }
    }

    let resolved_served_name = defaults.served_name_for_request(&oairequest.model);
    let model_name = resolved_served_name
        .clone()
        .unwrap_or_else(|| oairequest.model.clone());
    let framing = Framing {
        model: resolved_served_name,
        include_usage: false,
        single_call: oairequest.parallel_tool_calls == Some(false),
        structured: false,
        structured_schema: None,
    };

    // Handle background processing
    if background {
        let task_manager = get_background_task_manager();
        let task_id = task_manager.create_task(org.clone(), model_name.clone());

        // Return immediately with queued response
        let response = ResponseResource::new(
            task_id.clone(),
            model_name,
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_secs(),
        )
        .with_status(ResponseStatus::Queued)
        .with_metadata(metadata.clone().unwrap_or(Value::Null));

        // Spawn background task
        let state_clone = state.clone();
        let metadata_clone = metadata.clone();
        let headers_clone = headers.clone();
        let dispatch_clone = dispatch.clone();
        tokio::spawn(async move {
            let (bg_tx, mut bg_rx) = create_response_channel(None);

            let (mut request, _, conversation_history, _include_config, request_context) =
                match parse_openresponses_request(
                    oairequest,
                    state_clone.clone(),
                    &defaults,
                    bg_tx,
                    org.clone(),
                )
                .await
                {
                    Ok(x) => x,
                    Err(e) => {
                        task_manager.mark_failed(
                            &task_id,
                            ResponseError::new("parse_error", e.to_string()),
                        );
                        return;
                    }
                };
            crate::tenant::partition_for_headers(&mut request, &headers_clone, None);
            crate::learning::apply_project_dispatch_to_request(&mut request, &dispatch_clone);

            task_manager.mark_in_progress(&task_id);

            if let Err(e) =
                send_request_with_model(&state_clone, request, model_id.as_deref()).await
            {
                task_manager.mark_failed(&task_id, ResponseError::new("send_error", e.to_string()));
                return;
            }

            // Wait for response. Files are reachable via GET /v1/files/{id}.
            let response = loop {
                match bg_rx.recv().await {
                    Some(Response::AgenticToolCallProgress { .. }) => continue,
                    Some(Response::File(_)) => continue,
                    other => break other,
                }
            };

            match response {
                Some(Response::Done(mut chat_resp)) => {
                    framing.finish(&mut chat_resp);
                    let response = chat_response_to_response_resource(
                        &chat_resp,
                        task_id.clone(),
                        metadata_clone,
                        &request_context,
                    );

                    // Store if requested
                    if store {
                        let cache = get_response_cache();
                        let _ =
                            cache.store_response(org.as_deref(), task_id.clone(), response.clone());

                        if let Some(mut history) = conversation_history {
                            for choice in &chat_resp.choices {
                                if let Some(content) = &choice.message.content {
                                    history.push(Message {
                                        content: Some(MessageContent::from_text(content.clone())),
                                        role: choice.message.role.clone(),
                                        name: None,
                                        tool_calls: None,
                                        tool_call_id: None,
                                        reasoning_content: None,
                                    });
                                }
                            }
                            let _ = cache.store_conversation_history(
                                org.as_deref(),
                                task_id.clone(),
                                history,
                            );
                        }
                    }

                    task_manager.mark_completed(&task_id, response);
                }
                Some(Response::ModelError(msg, _partial_resp)) => {
                    task_manager
                        .mark_failed(&task_id, ResponseError::new("model_error", msg.to_string()));
                }
                Some(Response::ValidationError(e)) => {
                    task_manager.mark_failed(
                        &task_id,
                        ResponseError::new("validation_error", e.to_string()),
                    );
                }
                Some(Response::InternalError(e)) => {
                    task_manager.mark_failed(
                        &task_id,
                        ResponseError::new("internal_error", e.to_string()),
                    );
                }
                _ => {
                    task_manager.mark_failed(
                        &task_id,
                        ResponseError::new("unknown_error", "Unexpected response type"),
                    );
                }
            }
        });

        let mut resp = OpenResponsesResponder::Json(response).into_response();
        crate::learning::attach_delta_attribution_headers(resp.headers_mut(), &dispatch);
        return resp;
    }

    let adaptive_req = oairequest.adaptive_recurrence.clone();
    if !is_streaming_req {
        if let (Some(adapt), Some(cfg)) = (adaptive_req.as_ref(), model_cfg.as_ref()) {
            let mut base_req = oairequest;
            base_req.adaptive_recurrence = None;
            let base_req_c = base_req.clone();
            let req_ctx_slot = std::sync::Arc::new(std::sync::Mutex::new(None));
            let response_format = requested_response_format(&base_req);
            let req_ctx_slot_c = req_ctx_slot.clone();
            let result = crate::adaptive_inference::execute_served_adaptive_recurrence(
                &request_id,
                cfg,
                adapt,
                response_format.as_ref(),
                |pass_override| {
                    let mut pass_req = base_req_c.clone();
                    pass_req.passes = Some(pass_override);
                    let state_c = state.clone();
                    let defaults_c = defaults.clone();
                    let headers_c = headers.clone();
                    let dispatch_c = dispatch.clone();
                    let model_id_c = model_id.clone();
                    let org_c = org.clone();
                    let req_ctx_c = req_ctx_slot_c.clone();
                    async move {
                        let (tx_pass, mut rx_pass) = create_response_channel(None);
                        let (mut req, _, history, _, parsed_ctx) = parse_openresponses_request(
                            pass_req,
                            state_c.clone(),
                            &defaults_c,
                            tx_pass,
                            org_c,
                        )
                        .await
                        .map_err(|e| {
                            let resp: OpenResponsesResponder =
                                handle_request_error(state_c.clone(), e);
                            resp.into_response()
                        })?;
                        if let Ok(mut g) = req_ctx_c.lock() {
                            *g = Some((parsed_ctx, history));
                        }
                        crate::tenant::partition_for_headers(&mut req, &headers_c, None);
                        crate::learning::apply_project_dispatch_to_request(&mut req, &dispatch_c);
                        send_request_with_model(&state_c, req, model_id_c.as_deref())
                            .await
                            .map_err(|e| handle_error(state_c.clone(), e.into()).into_response())?;
                        let done = loop {
                            match rx_pass.recv().await {
                                Some(Response::AgenticToolCallProgress { .. }) => continue,
                                Some(Response::File(_)) => continue,
                                other => break other,
                            }
                        };
                        match done {
                            Some(Response::Done(chat_resp)) => Ok(chat_resp),
                            Some(Response::ValidationError(e)) => {
                                Err(OpenResponsesResponder::ValidationError(e).into_response())
                            }
                            Some(Response::InternalError(e)) => {
                                Err(OpenResponsesResponder::InternalError(e).into_response())
                            }
                            _ => Err(OpenResponsesResponder::InternalError(
                                anyhow::anyhow!("Unexpected response type").into(),
                            )
                            .into_response()),
                        }
                    }
                },
            )
            .await;

            let mut http_resp = match result {
                Ok(mut chat_resp) => {
                    framing.finish(&mut chat_resp);
                    let Some((req_ctx, conversation_history)) =
                        req_ctx_slot.lock().ok().and_then(|mut g| g.take())
                    else {
                        return OpenResponsesResponder::InternalError(
                            anyhow::anyhow!("Missing context for adaptive response").into(),
                        )
                        .into_response();
                    };
                    let response = chat_response_to_response_resource(
                        &chat_resp,
                        request_id.clone(),
                        metadata,
                        &req_ctx,
                    );
                    // Store if requested
                    if store {
                        let cache = get_response_cache();
                        let _ = cache.store_response(
                            org.as_deref(),
                            request_id.clone(),
                            response.clone(),
                        );

                        if let Some(mut history) = conversation_history {
                            for choice in &chat_resp.choices {
                                if let Some(content) = &choice.message.content {
                                    history.push(Message {
                                        content: Some(MessageContent::from_text(content.clone())),
                                        role: choice.message.role.clone(),
                                        name: None,
                                        tool_calls: None,
                                        tool_call_id: None,
                                        reasoning_content: None,
                                    });
                                }
                            }
                            let _ = cache.store_conversation_history(
                                org.as_deref(),
                                request_id,
                                history,
                            );
                        }
                    }

                    OpenResponsesResponder::Json(response).into_response()
                }
                Err(err_resp) => err_resp,
            };
            crate::learning::attach_delta_attribution_headers(http_resp.headers_mut(), &dispatch);
            return http_resp;
        }
    }

    let (mut request, is_streaming, conversation_history, _include_config, request_context) =
        match parse_openresponses_request(oairequest, state.clone(), &defaults, tx, org.clone())
            .await
        {
            Ok(x) => x,
            Err(e) => {
                let resp: OpenResponsesResponder = handle_request_error(state, e);
                return resp.into_response();
            }
        };
    crate::tenant::partition_for_headers(&mut request, &headers, None);
    crate::learning::apply_project_dispatch_to_request(&mut request, &dispatch);

    if let Err(e) = send_request_with_model(&state, request, model_id.as_deref()).await {
        return handle_error(state, e.into()).into_response();
    }

    let mut http_resp = if is_streaming {
        let streamer = OpenResponsesStreamer::new(
            rx,
            state.clone(),
            request_id.clone(),
            model_name,
            metadata,
            store,
            conversation_history,
            request_context,
        )
        .owned_by(org);

        OpenResponsesResponder::Sse(Sse::new(streamer).keep_alive(keep_alive())).into_response()
    } else {
        // Non-streaming response. Files are reachable via GET /v1/files/{id}.
        let mut rx = rx;
        let response = loop {
            match rx.recv().await {
                Some(Response::AgenticToolCallProgress { .. }) => continue,
                Some(Response::File(_)) => continue,
                other => break other,
            }
        };

        match response {
            Some(Response::Done(mut chat_resp)) => {
                framing.finish(&mut chat_resp);
                let response = chat_response_to_response_resource(
                    &chat_resp,
                    request_id.clone(),
                    metadata,
                    &request_context,
                );

                // Store if requested
                if store {
                    let cache = get_response_cache();
                    let _ =
                        cache.store_response(org.as_deref(), request_id.clone(), response.clone());

                    if let Some(mut history) = conversation_history {
                        for choice in &chat_resp.choices {
                            if let Some(content) = &choice.message.content {
                                history.push(Message {
                                    content: Some(MessageContent::from_text(content.clone())),
                                    role: choice.message.role.clone(),
                                    name: None,
                                    tool_calls: None,
                                    tool_call_id: None,
                                    reasoning_content: None,
                                });
                            }
                        }
                        let _ =
                            cache.store_conversation_history(org.as_deref(), request_id, history);
                    }
                }

                OpenResponsesResponder::Json(response).into_response()
            }
            Some(Response::ModelError(msg, mut partial_resp)) => {
                framing.finish(&mut partial_resp);
                let mut response = chat_response_to_response_resource(
                    &partial_resp,
                    request_id.clone(),
                    metadata,
                    &request_context,
                );
                response.error = Some(ResponseError::new("model_error", msg.to_string()));
                response.status = ResponseStatus::Failed;

                if store {
                    let cache = get_response_cache();
                    let _ =
                        cache.store_response(org.as_deref(), request_id.clone(), response.clone());
                }

                OpenResponsesResponder::ModelError(msg.to_string(), response).into_response()
            }
            Some(Response::ValidationError(e)) => {
                OpenResponsesResponder::ValidationError(e).into_response()
            }
            Some(Response::InternalError(e)) => {
                OpenResponsesResponder::InternalError(e).into_response()
            }
            _ => OpenResponsesResponder::InternalError(
                anyhow::anyhow!("Unexpected response type").into(),
            )
            .into_response(),
        }
    };
    crate::learning::attach_delta_attribution_headers(http_resp.headers_mut(), &dispatch);
    http_resp
}

/// Get response by ID endpoint
#[utoipa::path(
    get,
    tag = "Hanzo",
    path = "/v1/responses/{response_id}",
    params(("response_id" = String, Path, description = "The ID of the response to retrieve")),
    responses((status = 200, description = "Response object"))
)]
pub async fn get_response(
    State(_state): ExtractedState,
    headers: http::HeaderMap,
    Path(response_id): Path<String>,
) -> impl IntoResponse {
    match find_response(crate::tenant::org(&headers).as_deref(), &response_id) {
        Ok(Some(response)) => (StatusCode::OK, Json(response)).into_response(),
        Ok(None) => JsonError::new(format!("Response with ID '{response_id}' not found"))
            .to_response(StatusCode::NOT_FOUND),
        Err(e) => JsonError::new(format!(
            "Error retrieving response: {}",
            sanitize_error_message(&*e)
        ))
        .to_response(StatusCode::INTERNAL_SERVER_ERROR),
    }
}

/// Delete response by ID endpoint
#[utoipa::path(
    delete,
    tag = "Hanzo",
    path = "/v1/responses/{response_id}",
    params(("response_id" = String, Path, description = "The ID of the response to delete")),
    responses((status = 200, description = "Response deleted"))
)]
pub async fn delete_response(
    State(_state): ExtractedState,
    headers: http::HeaderMap,
    Path(response_id): Path<String>,
) -> impl IntoResponse {
    match remove_response(crate::tenant::org(&headers).as_deref(), &response_id) {
        Ok(deleted) => {
            if deleted {
                (
                    StatusCode::OK,
                    Json(serde_json::json!({
                        "deleted": true,
                        "id": response_id,
                        "object": "response.deleted"
                    })),
                )
                    .into_response()
            } else {
                JsonError::new(format!("Response with ID '{response_id}' not found"))
                    .to_response(StatusCode::NOT_FOUND)
            }
        }
        Err(e) => JsonError::new(format!(
            "Error deleting response: {}",
            sanitize_error_message(&*e)
        ))
        .to_response(StatusCode::INTERNAL_SERVER_ERROR),
    }
}

/// Cancel response endpoint
#[utoipa::path(
    post,
    tag = "Hanzo",
    path = "/v1/responses/{response_id}/cancel",
    params(("response_id" = String, Path, description = "The ID of the response to cancel")),
    responses((status = 200, description = "Response cancelled"))
)]
pub async fn cancel_response(
    State(_state): ExtractedState,
    headers: http::HeaderMap,
    Path(response_id): Path<String>,
) -> impl IntoResponse {
    if let Some(response) = cancel_task(crate::tenant::org(&headers).as_deref(), &response_id) {
        return (StatusCode::OK, Json(response)).into_response();
    }

    JsonError::new(format!(
        "Response with ID '{response_id}' not found or cannot be cancelled"
    ))
    .to_response(StatusCode::NOT_FOUND)
}

/// `owner`'s response `id`, from the background tasks first, then the stored responses.
fn find_response(owner: Option<&str>, id: &str) -> Result<Option<ResponseResource>> {
    if let Some(response) = get_background_task_manager().get_response(owner, id) {
        return Ok(Some(response));
    }
    get_response_cache().get_response(owner, id)
}

/// Deletes `owner`'s response `id` wherever it lives; false when `owner` has none.
fn remove_response(owner: Option<&str>, id: &str) -> Result<bool> {
    let task_deleted = get_background_task_manager().delete_task(owner, id);
    let cache_deleted = get_response_cache().delete_response(owner, id)?;
    Ok(task_deleted || cache_deleted)
}

/// Cancels `owner`'s queued or running background response `id`.
fn cancel_task(owner: Option<&str>, id: &str) -> Option<ResponseResource> {
    let task_manager = get_background_task_manager();
    if !task_manager.request_cancel(owner, id) {
        return None;
    }
    task_manager.mark_cancelled(id);
    task_manager.get_response(owner, id)
}

/// Handle errors
fn handle_error(
    state: SharedState,
    e: Box<dyn std::error::Error + Send + Sync + 'static>,
) -> OpenResponsesResponder {
    handle_completion_error(state, e)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    mod kv_isolation {
        use super::*;

        const ACME: Option<&str> = Some("acme");

        fn stored(owner: Option<&str>) -> String {
            let id = format!("resp_{}", Uuid::new_v4());
            let response = ResponseResource::new(id.clone(), "m".into(), 0);
            get_response_cache()
                .store_response(owner, id.clone(), response)
                .unwrap();
            id
        }

        #[test]
        fn a_stored_response_answers_only_its_org() {
            let id = stored(ACME);
            for caller in [Some("evil"), None] {
                assert!(find_response(caller, &id).unwrap().is_none(), "{caller:?}");
                assert!(!remove_response(caller, &id).unwrap(), "{caller:?}");
            }
            assert!(find_response(ACME, &id).unwrap().is_some());
            assert!(remove_response(ACME, &id).unwrap());
            assert!(find_response(ACME, &id).unwrap().is_none());
        }

        #[test]
        fn a_background_response_answers_only_its_org() {
            let tasks = get_background_task_manager();
            let id = tasks.create_task(ACME.map(str::to_owned), "m".into());
            for caller in [Some("evil"), None] {
                assert!(find_response(caller, &id).unwrap().is_none(), "{caller:?}");
                assert!(cancel_task(caller, &id).is_none(), "{caller:?}");
                assert!(!remove_response(caller, &id).unwrap(), "{caller:?}");
            }
            assert!(!tasks.is_cancel_requested(&id));
            assert!(cancel_task(ACME, &id).is_some());
            assert!(remove_response(ACME, &id).unwrap());
        }

        #[test]
        fn previous_response_id_reads_only_its_orgs_history() {
            let id = format!("resp_{}", Uuid::new_v4());
            let history = vec![Message {
                content: Some(MessageContent::from_text("acme's prompt".into())),
                role: "user".into(),
                name: None,
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            }];
            let cache = get_response_cache();
            cache
                .store_conversation_history(ACME, id.clone(), history)
                .unwrap();
            assert!(cache
                .get_conversation_history(Some("evil"), &id)
                .unwrap()
                .is_none());
            assert!(cache.get_conversation_history(None, &id).unwrap().is_none());
            assert!(cache.get_conversation_history(ACME, &id).unwrap().is_some());
        }
    }

    #[test]
    fn deserializes_multiturn_codex_openresponses_input() {
        let payload = json!({
            "model": "zen6-nano",
            "instructions": "You are Hanzo.",
            "stream": true,
            "parallel_tool_calls": false,
            "tool_choice": "auto",
            "tools": [
                {
                    "type": "function",
                    "name": "exec_command",
                    "description": "Run a shell command",
                    "parameters": { "type": "object", "properties": { "cmd": { "type": "string" } } }
                },
                {
                    "type": "custom",
                    "name": "apply_patch",
                    "description": "Apply patch"
                }
            ],
            "input": [
                {
                    "type": "message",
                    "role": "developer",
                    "content": [{ "type": "input_text", "text": "<permissions instructions>" }]
                },
                {
                    "type": "message",
                    "role": "user",
                    "content": [{ "type": "input_text", "text": "hi" }]
                },
                {
                    "type": "reasoning",
                    "id": "rs_1",
                    "summary": [{ "type": "summary_text", "text": "Brief greeting." }]
                },
                {
                    "type": "message",
                    "status": "completed",
                    "id": "msg_1",
                    "role": "assistant",
                    "content": [
                        { "type": "output_text", "text": "Hello! How can I help you today?" }
                    ]
                },
                {
                    "type": "function_call",
                    "id": "fc_1",
                    "call_id": "call_1",
                    "name": "exec_command",
                    "arguments": "{\"cmd\":\"pwd\"}",
                    "status": "completed"
                },
                {
                    "type": "function_call_output",
                    "call_id": "call_1",
                    "output": [
                        { "type": "input_text", "text": "/workspace" }
                    ]
                },
                {
                    "type": "custom_tool_call",
                    "call_id": "call_2",
                    "name": "apply_patch",
                    "input": "*** Begin Patch\n*** End Patch"
                },
                {
                    "type": "custom_tool_call_output",
                    "call_id": "call_2",
                    "output": "Applied."
                },
                {
                    "type": "web_search_call",
                    "id": "ws_1",
                    "status": "completed"
                },
                {
                    "role": "user",
                    "content": "4+4"
                }
            ]
        });

        let req: OpenResponsesCreateRequest =
            serde_json::from_value(payload).expect("multi-turn Codex request must deserialize");
        let Either::Left(messages) = req.input.into_either() else {
            panic!("expected item list");
        };

        assert_eq!(messages.len(), 8);
        assert_eq!(messages[0].role, "developer");
        assert_eq!(messages[1].role, "user");
        assert_eq!(messages[2].role, "assistant");
        assert_eq!(
            serde_json::to_value(&messages[2].content).unwrap(),
            json!("Hello! How can I help you today?")
        );
        assert_eq!(messages[3].role, "assistant");
        assert!(messages[3].tool_calls.is_some());
        assert_eq!(messages[4].role, "tool");
        assert_eq!(
            serde_json::to_value(&messages[4].content).unwrap(),
            json!("/workspace")
        );
        assert_eq!(messages[5].role, "assistant");
        assert_eq!(messages[6].role, "tool");
        assert_eq!(messages[7].role, "user");
        assert_eq!(
            serde_json::to_value(&messages[7].content).unwrap(),
            json!("4+4")
        );
    }

    #[test]
    fn malformed_known_item_type_still_fails_deserialization() {
        let bad = json!({
            "model": "zen6-nano",
            "input": [
                { "type": "message", "role": 123 }
            ]
        });
        assert!(serde_json::from_value::<OpenResponsesCreateRequest>(bad).is_err());
    }

    #[test]
    fn responses_request_parses_adaptive_schema_and_rejects_unavailable_execution() {
        let mut req: OpenResponsesCreateRequest = serde_json::from_value(json!({
            "model": "zen7", "input": "answer as JSON",
            "adaptive_recurrence": {"require_json_schema_check": true},
            "text": {"format": {"type":"json_object"}}
        }))
        .unwrap();
        assert!(matches!(
            requested_response_format(&req),
            Some(crate::openai::ResponseFormat::JsonObject)
        ));
        assert!(validate_adaptive_route(&req, false).is_err());
        assert!(validate_adaptive_route(&req, true).is_ok());
        req.background = Some(true);
        assert!(validate_adaptive_route(&req, true).is_err());
        req.adaptive_recurrence = None;
        assert!(validate_adaptive_route(&req, false).is_ok());
    }

    #[test]
    fn responses_request_parses_passes_adaptive_recurrence_and_execution_mode() {
        let raw = json!({
            "model": "zen7",
            "input": "Prove sqrt(2) is irrational.",
            "passes": "auto",
            "adaptive_recurrence": {
                "allow_l2_escalation": true,
                "low_margin_threshold": 0.4,
                "require_json_schema_check": true
            },
            "execution_mode": "sparse_attention"
        });
        let req: OpenResponsesCreateRequest = serde_json::from_value(raw).unwrap();
        assert_eq!(req.passes, Some(hanzo_engine::recurrence::Passes::Auto));
        let adapt = req.adaptive_recurrence.as_ref().unwrap();
        assert!(adapt.allow_l2_escalation);
        assert_eq!(adapt.low_margin_threshold, Some(0.4));
        assert!(adapt.require_json_schema_check);
        assert_eq!(
            req.execution_mode,
            Some(crate::adaptive_inference::RequestedExecutionMode::SparseAttention)
        );
    }
}
