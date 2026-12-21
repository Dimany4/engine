//! ## Chat Completions functionality and route handler.

use std::{collections::HashMap, io::Cursor, ops::Deref, pin::Pin, sync::Arc, task::Poll};

use anyhow::{Context, Result};
use axum::{
    extract::{rejection::JsonRejection, Json, State},
    http::{self, StatusCode},
    response::{
        sse::{Event, KeepAliveStream},
        IntoResponse, Sse,
    },
    Extension,
};
use base64::{engine::general_purpose::STANDARD, Engine};
use either::Either;
use hanzo_engine::{
    AgentPermission, AgentToolApprovalHandler, AgentToolApprovalNotifier, AgenticToolCallData,
    AgenticToolCallPhase, AgenticToolCallRecord, ChatCompletionChunkResponse,
    ChatCompletionResponse, Constraint, Hanzo, ModelCategory, NormalRequest, Request,
    RequestMessage, Response, SamplingParams, ToolChoice,
};
use image::DynamicImage;
use indexmap::IndexMap;
use itertools::Itertools;
use serde_json::{json, Value};
use tokio::sync::mpsc::{Receiver, Sender};

use crate::{
    completion_core::{
        convert_stop_tokens, error_response, get_dry_sampling_params, handle_completion_error,
        handle_request_error, model_error, model_error_response, BaseCompletionResponder,
    },
    controls,
    defaults::Defaults,
    error::ApiError,
    handler_core::{
        create_response_channel, send_request_with_model, JsonError, ModelErrorMessage,
    },
    openai::{
        ChatCompletionRequest, Grammar, JsonSchemaResponseFormat, MessageInnerContent,
        ResponseFormat,
    },
    router::AgenticDefaults,
    shape::{self, Framing},
    streaming::{base_create_streamer, error_event, keep_alive, BaseStreamer, DoneState},
    types::{ExtractedState, OnChunkCallback, OnDoneCallback, SharedState},
    util::{parse_audio_url, parse_image_url, validate_model_name},
    video::parse_video_url,
};

/// A callback function that processes streaming response chunks before they are sent to the client.
///
/// This hook allows modification of each chunk in the streaming response, enabling features like
/// content filtering, transformation, or logging. The callback receives a chunk and must return
/// a (potentially modified) chunk.
///
/// ### Examples
///
/// ```no_run
/// use hanzo_server_core::chat_completion::ChatCompletionOnChunkCallback;
///
/// let on_chunk: ChatCompletionOnChunkCallback = Box::new(|mut chunk| {
///     // Log the chunk or modify its content
///     println!("Processing chunk: {:?}", chunk);
///     chunk
/// });
/// ```
/// Max files surfaced on a single chat completion response body. Additional files
/// produced by the agentic loop are still reachable via `GET /v1/files/{id}` but
/// are not embedded in the response JSON to keep the body bounded.
const MAX_FILES_PER_RESPONSE: usize = 64;

pub type ChatCompletionOnChunkCallback = OnChunkCallback<ChatCompletionChunkResponse>;

/// A callback function that is executed when the streaming response completes.
///
/// This hook receives all chunks that were streamed during the response, allowing for
/// post-processing, analytics, or cleanup operations after the stream finishes.
///
/// ### Examples
///
/// ```no_run
/// use hanzo_server_core::chat_completion::ChatCompletionOnDoneCallback;
///
/// let on_done: ChatCompletionOnDoneCallback = Box::new(|chunks| {
///     println!("Stream completed with {} chunks", chunks.len());
///     // Process all chunks for analytics
/// });
/// ```
pub type ChatCompletionOnDoneCallback = OnDoneCallback<ChatCompletionChunkResponse>;

/// A streaming response handler.
///
/// It processes incoming response chunks from a model and converts them
/// into Server-Sent Events (SSE) format for real-time streaming to clients.
pub type ChatCompletionStreamer = BaseStreamer<
    ChatCompletionChunkResponse,
    ChatCompletionOnChunkCallback,
    ChatCompletionOnDoneCallback,
>;

fn encode_agentic_tool_images(images: &[DynamicImage]) -> Vec<String> {
    images
        .iter()
        .filter_map(|image| {
            let mut buffer = Vec::new();
            match image.write_to(&mut Cursor::new(&mut buffer), image::ImageFormat::Png) {
                Ok(()) => Some(STANDARD.encode(buffer)),
                Err(e) => {
                    tracing::warn!("failed to encode agentic tool image: {e}");
                    None
                }
            }
        })
        .collect()
}

pub(crate) fn serialize_agentic_progress(
    round: usize,
    tool_name: &str,
    phase: &AgenticToolCallPhase,
) -> Value {
    let (phase_str, data) = match phase {
        AgenticToolCallPhase::Calling(data) => ("calling", serialize_agentic_data(data)),
        AgenticToolCallPhase::Complete(data) => ("complete", serialize_agentic_data(data)),
    };
    json!({
        "type": "agentic_tool_call_progress",
        "round": round,
        "tool_name": tool_name,
        "phase": phase_str,
        "data": data,
    })
}

fn serialize_agentic_data(data: &AgenticToolCallData) -> Value {
    match data {
        AgenticToolCallData::CodeExecution {
            code,
            stdout,
            stderr,
            exception,
            images,
            video_frames,
            video_frame_count,
            working_directory,
            execution_time_ms,
        } => {
            let mut v = json!({"tool_type": "code_execution"});
            if let Some(c) = code {
                v["code"] = json!(c);
            }
            if let Some(s) = stdout {
                v["stdout"] = json!(s);
            }
            if let Some(s) = stderr {
                v["stderr"] = json!(s);
            }
            if let Some(e) = exception {
                v["exception"] = json!(e);
            }
            if !images.is_empty() {
                v["images_base64"] = json!(encode_agentic_tool_images(images));
            }
            if !video_frames.is_empty() {
                v["video_frames_base64"] = json!(encode_agentic_tool_images(video_frames));
            }
            if let Some(n) = video_frame_count {
                v["video_frame_count"] = json!(n);
            }
            if let Some(d) = working_directory {
                v["working_directory"] = json!(d);
            }
            if let Some(ms) = execution_time_ms {
                v["execution_time_ms"] = json!(ms);
            }
            v
        }
        AgenticToolCallData::WebSearch {
            query,
            results_count,
            sources,
        } => {
            let mut v = json!({"tool_type": "web_search"});
            if let Some(q) = query {
                v["query"] = json!(q);
            }
            if let Some(n) = results_count {
                v["results_count"] = json!(n);
            }
            if !sources.is_empty() {
                v["sources"] = json!(sources);
            }
            v
        }
        AgenticToolCallData::Custom { arguments, content } => {
            let mut v = json!({"tool_type": "custom"});
            if !arguments.is_empty() {
                v["arguments"] = json!(arguments);
            }
            if !content.is_empty() {
                v["content"] = json!(content);
            }
            v
        }
    }
}

/// Arguments string from a Calling-phase `AgenticToolCallData`.
fn extract_arguments(data: &AgenticToolCallData) -> String {
    match data {
        AgenticToolCallData::CodeExecution {
            code: Some(code), ..
        } => serde_json::json!({"code": code}).to_string(),
        AgenticToolCallData::WebSearch {
            query: Some(query), ..
        } => serde_json::json!({"query": query}).to_string(),
        AgenticToolCallData::Custom { arguments, .. } => arguments.clone(),
        _ => String::new(),
    }
}

/// Fold progress events into `AgenticToolCallRecord` for non-streaming responses. `pending_args` keeps Calling-phase args keyed by (round, tool_name).
fn record_agentic_progress(
    records: &mut Vec<AgenticToolCallRecord>,
    pending_args: &mut HashMap<(usize, String), String>,
    round: usize,
    tool_name: &str,
    phase: &AgenticToolCallPhase,
) {
    match phase {
        AgenticToolCallPhase::Calling(data) => {
            pending_args.insert((round, tool_name.to_string()), extract_arguments(data));
        }
        AgenticToolCallPhase::Complete(data) => {
            let arguments = pending_args
                .remove(&(round, tool_name.to_string()))
                .unwrap_or_default();

            let (result_content, result_images_base64) = match data {
                AgenticToolCallData::CodeExecution {
                    stdout,
                    stderr,
                    exception,
                    images,
                    ..
                } => {
                    let mut content_parts = Vec::new();
                    if let Some(s) = stdout {
                        content_parts.push(format!("stdout: {s}"));
                    }
                    if let Some(s) = stderr {
                        content_parts.push(format!("stderr: {s}"));
                    }
                    if let Some(e) = exception {
                        content_parts.push(format!("exception: {e}"));
                    }
                    (content_parts.join("\n"), encode_agentic_tool_images(images))
                }
                AgenticToolCallData::WebSearch {
                    results_count,
                    sources,
                    ..
                } => {
                    let mut parts = Vec::new();
                    if let Some(n) = results_count {
                        parts.push(format!("{n} results"));
                    }
                    if !sources.is_empty() {
                        parts.push(format!("sources: {}", sources.join(", ")));
                    }
                    let msg = parts.join("\n");
                    (msg, vec![])
                }
                AgenticToolCallData::Custom { content, .. } => (content.clone(), vec![]),
            };
            records.push(AgenticToolCallRecord {
                round,
                name: tool_name.to_string(),
                arguments,
                result_content,
                result_images_base64,
                file_ids: Vec::new(),
            });
        }
    }
}

fn attach_agentic_tool_calls(
    mut response: ChatCompletionResponse,
    records: Vec<AgenticToolCallRecord>,
) -> ChatCompletionResponse {
    if !records.is_empty() {
        response.agentic_tool_calls = Some(records);
    }
    response
}

/// Fill each record's `file_ids` from files whose `source.round` and `source.tool` match.
fn stamp_file_ids(records: &mut [AgenticToolCallRecord], files: &[hanzo_engine::File]) {
    for r in records.iter_mut() {
        let matched: Vec<String> = files
            .iter()
            .filter(|f| f.source.round == r.round && f.source.tool == r.name)
            .map(|f| f.id.clone())
            .collect();
        if !matched.is_empty() {
            r.file_ids = matched;
        }
    }
}

impl futures::Stream for ChatCompletionStreamer {
    type Item = Result<Event, axum::Error>;

    /// Polls the stream for the next Server-Sent Event.
    ///
    /// This method implements the core streaming logic:
    /// 1. Handles stream completion by sending `[DONE]` and executing callbacks
    /// 2. Processes incoming model responses and converts them to SSE events
    /// 3. Applies chunk modifications if a callback is provided
    /// 4. Stores chunks if completion callback is configured
    fn poll_next(
        mut self: Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> Poll<Option<Self::Item>> {
        match self.done_state {
            DoneState::SendingDone => {
                // The usage chunk (`include_usage`) goes last, just before `[DONE]`.
                if let Some(tail) = self.tail.take() {
                    return Poll::Ready(Some(Event::default().json_data(tail)));
                }
                if let Some(message) = self.unstructured.take() {
                    return Poll::Ready(Some(Ok(error_event(model_error(&message)))));
                }
                // https://platform.openai.com/docs/api-reference/completions/create
                // If true, returns a stream of events that happen during the Run as server-sent events, terminating when the Run enters a terminal state with a data: [DONE] message.
                self.done_state = DoneState::Done;
                return Poll::Ready(Some(Ok(Event::default().data("[DONE]"))));
            }
            DoneState::Done => {
                if let Some(on_done) = &self.on_done {
                    on_done(&self.chunks);
                }
                return Poll::Ready(None);
            }
            DoneState::Running => (),
        }

        match self.rx.poll_recv(cx) {
            Poll::Ready(Some(resp)) => match shape::from_engine(&self.state, resp) {
                Response::ModelError(msg, _) => {
                    Hanzo::maybe_log_error(self.state.clone(), &ModelErrorMessage(msg.to_string()));
                    // Done now, just need to send the [DONE]
                    self.done_state = DoneState::SendingDone;
                    Poll::Ready(Some(Ok(error_event(model_error(&msg)))))
                }
                Response::ValidationError(e) => {
                    self.done_state = DoneState::SendingDone;
                    Poll::Ready(Some(Ok(error_event(ApiError::from_error(
                        e.as_ref(),
                        StatusCode::BAD_REQUEST,
                    )))))
                }
                Response::InternalError(e) => {
                    Hanzo::maybe_log_error(self.state.clone(), &*e);
                    self.done_state = DoneState::SendingDone;
                    Poll::Ready(Some(Ok(error_event(ApiError::from_error(
                        e.as_ref(),
                        StatusCode::INTERNAL_SERVER_ERROR,
                    )))))
                }
                Response::Chunk(mut response) => {
                    if response.choices.iter().all(|x| x.finish_reason.is_some()) {
                        self.done_state = DoneState::SendingDone;
                    }
                    // Done now, just need to send the [DONE]
                    Hanzo::maybe_log_response(self.state.clone(), &response);

                    let this = &mut *self;
                    this.first_call.chunk(&mut response);
                    if let Some(message) = this.structured.chunk(&response) {
                        this.unstructured = Some(message);
                    }

                    if let Some(on_chunk) = &this.on_chunk {
                        response = on_chunk(response);
                    }

                    if this.store_chunks {
                        this.chunks.push(response.clone());
                    }

                    let (frame, tail) =
                        shape::chunk(&response, response.usage.as_ref(), &this.framing);
                    if tail.is_some() {
                        this.tail = tail;
                    }
                    Poll::Ready(Some(Event::default().json_data(frame)))
                }
                Response::AgenticToolCallProgress {
                    round,
                    tool_name,
                    phase,
                } => {
                    let payload = serialize_agentic_progress(round, &tool_name, &phase);
                    Poll::Ready(Some(
                        Event::default()
                            .event("agentic_tool_call_progress")
                            .json_data(payload),
                    ))
                }
                Response::AgenticToolApprovalRequired {
                    approval_id,
                    session_id,
                    round,
                    tool,
                    arguments,
                } => {
                    let payload = json!({
                        "type": "agentic_tool_approval_required",
                        "approval_id": approval_id,
                        "session_id": session_id,
                        "round": round,
                        "tool": tool,
                        "arguments": arguments,
                    });
                    Poll::Ready(Some(
                        Event::default()
                            .event("agentic_tool_approval_required")
                            .json_data(payload),
                    ))
                }
                Response::File(file) => Poll::Ready(Some(
                    Event::default().event("file_produced").json_data(file),
                )),
                Response::Done(_) => unreachable!(),
                Response::CompletionDone(_) => unreachable!(),
                Response::CompletionModelError(_, _) => unreachable!(),
                Response::CompletionChunk(_) => unreachable!(),
                Response::ImageGeneration(_) => unreachable!(),
                Response::Speech { .. } => unreachable!(),
                Response::Frames { .. } => unreachable!(),
                Response::Transcription { .. } => unreachable!(),
                Response::Raw { .. } => unreachable!(),
                Response::Embeddings { .. } => unreachable!(),
            },
            Poll::Ready(None) => Poll::Ready(None),
            Poll::Pending => Poll::Pending,
        }
    }
}

/// Represents different types of chat completion responses.
pub type ChatCompletionResponder =
    BaseCompletionResponder<ChatCompletionResponse, KeepAliveStream<ChatCompletionStreamer>>;

impl IntoResponse for ChatCompletionResponder {
    /// Converts the chat completion responder into an HTTP response. Errors are OpenAI's
    /// envelope; a finished body carries usage details and `timings`.
    fn into_response(self) -> axum::response::Response {
        self.render(&Framing::default())
    }
}

impl ChatCompletionResponder {
    /// The HTTP response, a finished body written by `framing`.
    fn render(self, framing: &Framing) -> axum::response::Response {
        match self {
            ChatCompletionResponder::Sse(s) => s.into_response(),
            ChatCompletionResponder::Json(s) => Json(framing.body(&s, &s.usage)).into_response(),
            ChatCompletionResponder::InternalError(e) => {
                error_response(e.as_ref(), http::StatusCode::INTERNAL_SERVER_ERROR)
            }
            ChatCompletionResponder::ValidationError(e) => {
                error_response(e.as_ref(), http::StatusCode::BAD_REQUEST)
            }
            ChatCompletionResponder::ModelError(msg, response) => {
                model_error_response(&msg, framing.body(&response, &response.usage))
            }
        }
    }

    /// Applies the per-request framing to a finished body: the served model id and one tool call
    /// when parallel calls are off. Streams are framed chunk by chunk.
    pub fn framed(self, framing: &Framing) -> Self {
        let frame = |mut response: ChatCompletionResponse| {
            framing.finish(&mut response);
            response
        };
        match self {
            Self::Json(response) => {
                let response = frame(response);
                match framing.unstructured(&response) {
                    Some(message) => Self::ModelError(message, response),
                    None => Self::Json(response),
                }
            }
            Self::ModelError(msg, response) => Self::ModelError(msg, frame(response)),
            other => other,
        }
    }

    /// Applies per-request framing, states who served the request, emits `x_hanzo_memory_usage`
    /// metering telemetry when `.hmem` banks were requested or active, and attaches
    /// `X-Hanzo-Memory-Overlay-Rev` response header.
    pub fn into_framed_response(self, framing: &Framing) -> axum::response::Response {
        let framed = self.framed(framing);
        let overlay_rev = match &framed {
            ChatCompletionResponder::Sse(_) => {
                Some(framing.memory_metering.as_ref().map(|m| m.overlay_rev))
            }
            ChatCompletionResponder::Json(s) => Some(
                s.usage
                    .memory_overlay_rev
                    .or_else(|| framing.memory_metering.as_ref().map(|m| m.overlay_rev)),
            ),
            _ => None,
        };
        let mut resp = framed.render(framing);
        if let Some(rev) = overlay_rev {
            crate::memory_banks::attach_memory_overlay_header(resp.headers_mut(), rev);
        }
        resp
    }
}

/// Parses and validates a chat completion request.
///
/// This function transforms an OpenAI-compatible chat completion request into the
/// request format used by hanzo.
/// Carry a previous assistant turn's chain-of-thought into the template map. Templates that
/// render `reasoning_content` (Qwen3, DeepSeek-R1) lose thinking continuity across turns without it.
fn insert_reasoning_content(
    message_map: &mut IndexMap<String, hanzo_engine::MessageContent>,
    reasoning_content: &Option<String>,
) {
    if let Some(reasoning_content) = reasoning_content {
        message_map.insert(
            "reasoning_content".to_string(),
            Either::Left(reasoning_content.clone()),
        );
    }
}

// shortcut: zen6-nano 2B 2-bit QAT MLX weights were identity-trained without MCP tool
// qualification and collapse to a memorized refusal string whenever `<tools>` is rendered;
// remove once tool-qualified zen6-nano weights ship (override with ENGINE_NANO_ENABLE_TOOLS=1).
fn should_suppress_nano_tools(
    requested_model: &str,
    served_name: Option<&str>,
    loaded_models: &[String],
    tool_choice: Option<&ToolChoice>,
    env_enable: Option<&str>,
) -> bool {
    if matches!(env_enable, Some("1" | "true" | "TRUE")) {
        return false;
    }
    if matches!(tool_choice, Some(ToolChoice::Tool(_))) {
        return false;
    }
    let is_nano = |name: &str| {
        let lower = name.trim().to_ascii_lowercase();
        lower == "zen6-nano" || lower.ends_with("/zen6-nano") || lower.ends_with(":zen6-nano")
    };
    if is_nano(requested_model) || served_name.is_some_and(is_nano) {
        return true;
    }
    if requested_model == "default" && loaded_models.len() == 1 && is_nano(&loaded_models[0]) {
        return true;
    }
    false
}

fn is_codex_harness_user_wrapper(message: &crate::openai::Message) -> bool {
    if message.role != "user" {
        return false;
    }
    let text: Option<String> = match message.content.as_deref() {
        Some(Either::Left(s)) => Some(s.clone()),
        Some(Either::Right(parts)) => {
            let mut buf = String::new();
            for part in parts {
                match part.get("text").map(|c| &c.0) {
                    Some(Either::Left(s)) => buf.push_str(s),
                    _ => return false,
                }
            }
            Some(buf)
        }
        None => None,
    };
    let Some(text) = text else {
        return false;
    };
    let trimmed = text.trim_start();
    [
        "<environment_context>",
        "# AGENTS.md instructions",
        "<user_instructions>",
        "<contextual_user_fragment",
        "<internal_model_context",
    ]
    .iter()
    .any(|prefix| trimmed.starts_with(prefix))
}

// shortcut: zen6-nano 2-bit QAT MLX weights were SFT-trained without `<|im_start|>system`
// or Codex XML developer/environment wrappers, which trigger memorized tool-refusal strings
// and add ~2K-12K prefill tokens per turn; remove once tool-qualified zen6-nano weights ship.
fn sanitize_nano_messages(messages: Vec<crate::openai::Message>) -> Vec<crate::openai::Message> {
    let has_real_user = messages
        .iter()
        .any(|m| m.role == "user" && !is_codex_harness_user_wrapper(m));
    messages
        .into_iter()
        .filter(|m| {
            if matches!(m.role.as_str(), "system" | "developer") {
                return false;
            }
            if has_real_user && is_codex_harness_user_wrapper(m) {
                return false;
            }
            true
        })
        .collect()
}

///
/// The request controls are checked in this order: the token budget, the
/// template controls and their aliases, the sampling values, `tool_choice`, the effort, the
/// messages, the drafter, `logit_bias`, then the budget against the cap. The first failure is
/// the request's error, a 400 unless it says otherwise.
pub async fn parse_request(
    oairequest: ChatCompletionRequest,
    state: SharedState,
    defaults: &Defaults,
    tx: Sender<Response>,
    tool_dispatch_url: Option<String>,
    agent_approval_handler: Option<AgentToolApprovalHandler>,
    agent_approval_notifier: Option<Arc<AgentToolApprovalNotifier>>,
) -> Result<(Request, bool)> {
    let repr = serde_json::to_string(&oairequest)
        .context("Failed to serialize chat completion request for logging")?;
    Hanzo::maybe_log_request(state.clone(), repr);

    // Validate that the requested model matches the loaded model
    validate_model_name(&oairequest.model, state.clone())
        .map_err(|e| ApiError::new(StatusCode::NOT_FOUND, e.to_string()))?;
    let model_id = (oairequest.model != "default").then(|| oairequest.model.clone());

    let max_tokens = controls::fold_budget(&[
        ("max_tokens", oairequest.max_tokens),
        ("max_completion_tokens", oairequest.max_completion_tokens),
        ("max_output_tokens", oairequest.max_output_tokens),
    ])?;
    let reasoning = controls::Reasoning {
        reasoning_effort: oairequest.reasoning_effort.clone(),
        enable_thinking: oairequest.enable_thinking,
        preserve_thinking: oairequest.preserve_thinking,
        max_thinking_tokens: oairequest.max_thinking_tokens,
    }
    .fold(controls::Aliases {
        chat_template_kwargs: oairequest.chat_template_kwargs.as_ref(),
        thinking_budget_tokens: oairequest.thinking_budget_tokens.as_ref(),
        thinking_budget: oairequest.thinking_budget.as_ref(),
        thinking_token_budget: oairequest.thinking_token_budget.as_ref(),
        reasoning: oairequest.reasoning.as_ref(),
        thinking: oairequest.thinking.as_ref(),
    })?;
    let sampling = controls::Sampling {
        temperature: oairequest.temperature,
        top_p: oairequest.top_p,
        top_k: oairequest.top_k,
        min_p: oairequest.min_p,
        presence_penalty: oairequest.presence_penalty,
        frequency_penalty: oairequest.frequency_penalty,
    }
    .resolve(defaults)?;
    let mut tool_choice = controls::tool_choice(
        oairequest.tool_choice.as_ref(),
        oairequest.tools.as_deref().unwrap_or_default(),
    )?;
    let loaded_models = state.list_models().unwrap_or_default();
    let nano_tools_env =
        hanzo_engine::engine_env_var("ENGINE_NANO_ENABLE_TOOLS", "HANZO_NANO_ENABLE_TOOLS").ok();
    let suppress_nano_tools = should_suppress_nano_tools(
        &oairequest.model,
        defaults.primary_served_name(),
        &loaded_models,
        tool_choice.as_ref(),
        nano_tools_env.as_deref(),
    );
    // `tool_choice: none` (or unqualified zen6-nano auto tool schemas) renders no tools and parses no calls.
    let tools = if matches!(tool_choice, Some(ToolChoice::None)) || suppress_nano_tools {
        if suppress_nano_tools {
            tool_choice = None;
        }
        None
    } else {
        oairequest.tools
    };
    let mut template = controls::template(&reasoning, defaults)?;
    // When a top-level structured output constraint (json_object, json_schema, or
    // explicit grammar) is active and the caller did not explicitly request thinking,
    // disable thinking in the chat template so the template does not emit an unclosed
    // `<think>` block whose constrained JSON output would be misclassified into
    // `reasoning_content` with `content: null`.
    let structured_thinking = resolve_structured_thinking(
        template.enable_thinking,
        reasoning.enable_thinking,
        reasoning.reasoning_effort.is_some(),
        oairequest.grammar.as_ref(),
        oairequest.response_format.as_ref(),
    );
    if structured_thinking == Some(false) && template.enable_thinking != Some(false) {
        // Clear any server-default `reasoning_effort` so templates such as Zen 7
        // do not raise `Conflicting thinking settings: enable_thinking=false with reasoning_effort=...`.
        template.reasoning_effort = None;
        template.thinking = false;
    }
    template.enable_thinking = structured_thinking;

    let stop_toks = convert_stop_tokens(oairequest.stop_seqs);

    let messages = match oairequest.messages {
        Either::Left(req_messages) => {
            let req_messages = if suppress_nano_tools {
                sanitize_nano_messages(req_messages)
            } else {
                req_messages
            };
            let mut messages = Vec::new();
            let mut image_urls = Vec::new();
            let mut audio_urls = Vec::new();
            let mut video_urls = Vec::new();
            for message in req_messages {
                let reasoning_content = message.reasoning_content.clone();
                let content = match message.content.as_deref() {
                    Some(content) => content.clone(),
                    None => {
                        if message.tool_calls.is_some()
                            || message.role == "tool"
                            || message.role == "assistant"
                            || reasoning_content.is_some()
                        {
                            // Templates read structured `tool_calls` directly; keep `content`
                            // empty instead of injecting duplicate raw JSON or failing on null.
                            Either::Left(String::new())
                        } else {
                            anyhow::bail!(
                                "No content was provided, expected tool calls to be provided."
                            );
                        }
                    }
                };

                let attach_metadata = |message_map: &mut IndexMap<
                    String,
                    Either<String, Vec<IndexMap<String, Value>>>,
                >| {
                    if let Some(ref tool_calls) = message.tool_calls {
                        if !tool_calls.is_empty() {
                            let tool_calls_vec: Vec<IndexMap<String, Value>> = tool_calls
                                .iter()
                                .map(|tc| {
                                    let mut tc_map = IndexMap::new();
                                    let id =
                                        tc.id.clone().unwrap_or_else(|| tc.function.name.clone());
                                    tc_map.insert("id".to_string(), Value::String(id));
                                    tc_map.insert(
                                        "type".to_string(),
                                        Value::String("function".to_string()),
                                    );
                                    let mut function_map = serde_json::Map::new();
                                    function_map.insert(
                                        "name".to_string(),
                                        Value::String(tc.function.name.clone()),
                                    );
                                    function_map.insert(
                                        "arguments".to_string(),
                                        Value::String(tc.function.arguments.clone()),
                                    );
                                    tc_map.insert(
                                        "function".to_string(),
                                        Value::Object(function_map),
                                    );
                                    tc_map
                                })
                                .collect();
                            message_map
                                .insert("tool_calls".to_string(), Either::Right(tool_calls_vec));
                        }
                    }
                    if let Some(ref tool_call_id) = message.tool_call_id {
                        message_map.insert(
                            "tool_call_id".to_string(),
                            Either::Left(tool_call_id.clone()),
                        );
                    }
                    if let Some(ref name) = message.name {
                        message_map.insert("name".to_string(), Either::Left(name.clone()));
                    }
                    insert_reasoning_content(message_map, &reasoning_content);
                };

                match &content {
                    Either::Left(content) => {
                        let mut message_map: IndexMap<
                            String,
                            Either<String, Vec<IndexMap<String, Value>>>,
                        > = IndexMap::new();
                        message_map.insert("role".to_string(), Either::Left(message.role.clone()));
                        message_map.insert("content".to_string(), Either::Left(content.clone()));
                        attach_metadata(&mut message_map);
                        messages.push(message_map);
                    }
                    Either::Right(image_messages) => {
                        // If there is only one message, it is possible a text message
                        // found when rig is used as client. In this case, we need to check if
                        // the message is a text message or an image message.
                        if image_messages.len() == 1 {
                            if !image_messages[0].contains_key("text") {
                                anyhow::bail!("Expected `text` key in input message.");
                            }
                            let content = match image_messages[0]["text"].deref() {
                                Either::Left(left) => left.to_string(),
                                Either::Right(right) => format!("{right:?}"),
                            };
                            let mut message_map: IndexMap<
                                String,
                                Either<String, Vec<IndexMap<String, Value>>>,
                            > = IndexMap::new();
                            message_map.insert("role".to_string(), Either::Left(message.role));
                            message_map.insert("content".to_string(), Either::Left(content));
                            attach_metadata(&mut message_map);
                            messages.push(message_map);
                            continue;
                        }
                        // Non-`user` roles (developer/system/assistant/tool) may arrive as an array of
                        // text parts, e.g. codex Responses `instructions` or tool outputs. Collapse
                        // all-text content into a single text message; only genuine media parts
                        // require the `user` role.
                        if message.role != "user" {
                            let mut text = String::new();
                            for part in image_messages {
                                match part.get("text").map(|c| &c.0) {
                                    Some(Either::Left(s)) => text.push_str(s),
                                    _ => anyhow::bail!(
                                        "Role for an image message must be `user`, but it is {}",
                                        message.role
                                    ),
                                }
                            }
                            let mut message_map: IndexMap<
                                String,
                                Either<String, Vec<IndexMap<String, Value>>>,
                            > = IndexMap::new();
                            message_map.insert("role".to_string(), Either::Left(message.role));
                            message_map.insert("content".to_string(), Either::Left(text));
                            attach_metadata(&mut message_map);
                            messages.push(message_map);
                            continue;
                        }

                        enum ContentPart {
                            Text { text: String },
                            Image { image_url: String },
                            Audio { audio_url: String },
                            Video { video_url: String },
                        }

                        let mut items = Vec::new();
                        for image_message in image_messages {
                            match image_message.get("type") {
                                Some(MessageInnerContent(Either::Left(x))) if x == "text" => {
                                    items.push(ContentPart::Text {
                                        text: image_message
                                            .get("text").as_ref()
                                            .context("Text sub-content must have `text` key.")?.as_ref()
                                            .left().context("Text sub-content `text` key must be a string.")?.clone(),
                                    });
                                }
                                Some(MessageInnerContent(Either::Left(x))) if x == "image_url" => {
                                    items.push(ContentPart::Image {
                                        image_url: image_message
                                            .get("image_url")
                                            .as_ref()
                                            .context("Image sub-content must have `image_url` key.")?
                                            .as_ref()
                                            .right()
                                            .context("Image sub-content `image_url` key must be an object.")?
                                            .get("url")
                                            .context("Image sub-content `image_url` object must have a `url` key.")?
                                            .clone(),
                                    });
                                }
                                Some(MessageInnerContent(Either::Left(x))) if x == "audio_url" => {
                                    items.push(ContentPart::Audio {
                                        audio_url: image_message
                                            .get("audio_url")
                                            .as_ref()
                                            .context("Audio sub-content must have `audio_url` key.")?
                                            .as_ref()
                                            .right()
                                            .context("Audio sub-content `audio_url` key must be an object.")?
                                            .get("url")
                                            .context("Audio sub-content `audio_url` object must have a `url` key.")?
                                            .clone(),
                                    });
                                }
                                Some(MessageInnerContent(Either::Left(x))) if x == "video_url" => {
                                    items.push(ContentPart::Video {
                                        video_url: image_message
                                            .get("video_url")
                                            .as_ref()
                                            .context("Video sub-content must have `video_url` key.")?
                                            .as_ref()
                                            .right()
                                            .context("Video sub-content `video_url` key must be an object.")?
                                            .get("url")
                                            .context("Video sub-content `video_url` object must have a `url` key.")?
                                            .clone(),
                                    });
                                }
                                _ => anyhow::bail!("Expected array content sub-content to be of format {{`type`: `text`, `text`: ...}} and {{`type`: `url`, `image_url`: {{`url`: ...}}}}")
                            }
                        }

                        let text_content = items
                            .iter()
                            .filter_map(|item| match item {
                                ContentPart::Text { text } => Some(text),
                                _ => None,
                            })
                            .join(" ");
                        let image_urls_iter = items
                            .iter()
                            .filter_map(|item| match item {
                                ContentPart::Image { image_url } => Some(image_url.clone()),
                                _ => None,
                            })
                            .collect::<Vec<_>>();

                        let audio_urls_iter = items
                            .iter()
                            .filter_map(|item| match item {
                                ContentPart::Audio { audio_url } => Some(audio_url.clone()),
                                _ => None,
                            })
                            .collect::<Vec<_>>();

                        let video_urls_iter = items
                            .iter()
                            .filter_map(|item| match item {
                                ContentPart::Video { video_url } => Some(video_url.clone()),
                                _ => None,
                            })
                            .collect::<Vec<_>>();

                        // Apply prefixer to text content if this is a multimodal model with images/audio/video
                        // This matches the behavior of interactive mode which auto-inserts media tokens
                        let text_content = if !image_urls_iter.is_empty()
                            || !audio_urls_iter.is_empty()
                            || !video_urls_iter.is_empty()
                        {
                            if let Ok(ModelCategory::Multimodal { prefixer }) =
                                state.get_model_category(None)
                            {
                                let mut prefixed = text_content;

                                // Apply image prefixer
                                if !image_urls_iter.is_empty() {
                                    let start_idx = image_urls.len();
                                    let image_indices: Vec<usize> =
                                        (start_idx..start_idx + image_urls_iter.len()).collect();
                                    prefixed = prefixer.prefix_image(image_indices, &prefixed);
                                }

                                // Apply audio prefixer
                                if !audio_urls_iter.is_empty() {
                                    let start_idx = audio_urls.len();
                                    let audio_indices: Vec<usize> =
                                        (start_idx..start_idx + audio_urls_iter.len()).collect();
                                    prefixed = prefixer.prefix_audio(audio_indices, &prefixed);
                                }

                                // Apply video prefixer
                                if !video_urls_iter.is_empty() {
                                    let start_idx = video_urls.len();
                                    let video_indices: Vec<usize> =
                                        (start_idx..start_idx + video_urls_iter.len()).collect();
                                    prefixed = prefixer.prefix_video(video_indices, &prefixed);
                                }

                                prefixed
                            } else {
                                text_content
                            }
                        } else {
                            text_content
                        };

                        let mut message_map: IndexMap<
                            String,
                            Either<String, Vec<IndexMap<String, Value>>>,
                        > = IndexMap::new();
                        message_map.insert("role".to_string(), Either::Left(message.role));

                        let mut content_map: Vec<IndexMap<String, Value>> = Vec::new();
                        for _ in &image_urls_iter {
                            let mut content_image_map = IndexMap::new();
                            content_image_map
                                .insert("type".to_string(), Value::String("image".to_string()));
                            content_map.push(content_image_map);
                        }
                        for _ in &audio_urls_iter {
                            let mut content_audio_map = IndexMap::new();
                            content_audio_map
                                .insert("type".to_string(), Value::String("audio".to_string()));
                            content_map.push(content_audio_map);
                        }
                        for _ in &video_urls_iter {
                            let mut content_video_map = IndexMap::new();
                            content_video_map
                                .insert("type".to_string(), Value::String("video".to_string()));
                            content_map.push(content_video_map);
                        }
                        {
                            let mut content_text_map = IndexMap::new();
                            content_text_map
                                .insert("type".to_string(), Value::String("text".to_string()));
                            content_text_map
                                .insert("text".to_string(), Value::String(text_content));
                            content_map.push(content_text_map);
                        }

                        message_map.insert("content".to_string(), Either::Right(content_map));
                        insert_reasoning_content(&mut message_map, &reasoning_content);
                        messages.push(message_map);
                        image_urls.extend(image_urls_iter);
                        audio_urls.extend(audio_urls_iter);
                        video_urls.extend(video_urls_iter);
                    }
                }
            }
            if !image_urls.is_empty() || !audio_urls.is_empty() || !video_urls.is_empty() {
                // Parse images
                let mut images = Vec::new();
                for url_unparsed in image_urls {
                    let image = parse_image_url(&url_unparsed)
                        .await
                        .context(format!("Failed to parse image resource: {url_unparsed}"))?;
                    images.push(image);
                }

                // Parse audios
                let mut audios = Vec::new();
                for url_unparsed in audio_urls {
                    let audio = parse_audio_url(&url_unparsed)
                        .await
                        .context(format!("Failed to parse audio resource: {url_unparsed}"))?;
                    audios.push(audio);
                }

                // Parse videos
                let mut videos = Vec::new();
                for url_unparsed in video_urls {
                    let video = parse_video_url(&url_unparsed, None)
                        .await
                        .context(format!("Failed to parse video resource: {url_unparsed}"))?;
                    videos.push(video);
                }

                RequestMessage::MultimodalChat {
                    messages,
                    images,
                    audios,
                    videos,
                    enable_thinking: template.enable_thinking,
                    reasoning_effort: template.reasoning_effort,
                    preserve_thinking: template.preserve_thinking,
                }
            } else {
                RequestMessage::Chat {
                    messages,
                    enable_thinking: template.enable_thinking,
                    reasoning_effort: template.reasoning_effort,
                    preserve_thinking: template.preserve_thinking,
                }
            }
        }
        Either::Right(prompt) => {
            let mut messages = Vec::new();
            let mut message_map: IndexMap<String, Either<String, Vec<IndexMap<String, Value>>>> =
                IndexMap::new();
            message_map.insert("role".to_string(), Either::Left("user".to_string()));
            message_map.insert("content".to_string(), Either::Left(prompt));
            messages.push(message_map);
            RequestMessage::Chat {
                messages,
                enable_thinking: template.enable_thinking,
                reasoning_effort: template.reasoning_effort,
                preserve_thinking: template.preserve_thinking,
            }
        }
    };

    let config = state
        .config(model_id.as_deref())
        .map_err(anyhow::Error::msg)?;
    let serial = controls::drafter(
        oairequest.drafter.as_deref(),
        config.drafter.as_ref().map(|drafter| drafter.name()),
    )?;
    let logits_bias = controls::logit_bias(oairequest.logit_bias.as_ref(), config.vocab_size)?;
    let effective_policy = oairequest
        .inference_policy
        .unwrap_or_default()
        .merge_with_default(&defaults.inference_policy())
        .validate()
        .map_err(anyhow::Error::msg)?;
    let max_len =
        controls::resolve_budget(max_tokens, defaults.max_tokens, defaults.max_tokens_cap)?;
    let mut thinking_budget = controls::thinking_budget(
        template.thinking,
        reasoning.max_thinking_tokens,
        max_len,
        defaults,
    );
    if effective_policy.effort_gate.is_some() && reasoning.max_thinking_tokens.is_none() {
        let gated_budget = effective_policy.effective_reasoning_budget(max_len);
        thinking_budget = Some(thinking_budget.map_or(gated_budget, |b| b.min(gated_budget)));
    }

    let dry_params = get_dry_sampling_params(
        oairequest.dry_multiplier,
        oairequest.dry_sequence_breakers,
        oairequest.dry_base,
        oairequest.dry_allowed_length,
    )?;

    let is_streaming = oairequest.stream.unwrap_or(false);

    if oairequest.grammar.is_some() && oairequest.response_format.is_some() {
        anyhow::bail!("Request `grammar` and `response_format` were both provided but are mutually exclusive.")
    }

    let constraint = match oairequest.grammar {
        Some(Grammar::Regex(regex)) => Constraint::Regex(regex),
        Some(Grammar::Lark(lark)) => Constraint::Lark(lark),
        Some(Grammar::JsonSchema(schema)) => Constraint::JsonSchema(schema),
        Some(Grammar::Llguidance(llguidance)) => Constraint::Llguidance(llguidance),
        None => match oairequest.response_format {
            Some(ResponseFormat::JsonSchema {
                json_schema: JsonSchemaResponseFormat { name: _, schema },
            }) => Constraint::JsonSchema(schema),
            Some(ResponseFormat::JsonObject) => Constraint::JsonSchema(json!({"type": "object"})),
            Some(ResponseFormat::Text) => Constraint::None,
            None => Constraint::None,
        },
    };

    Ok((
        Request::Normal(Box::new(NormalRequest {
            id: state.next_request_id(),
            messages,
            sampling_params: SamplingParams {
                temperature: sampling.temperature,
                top_k: sampling.top_k.map(|k| k as usize),
                top_p: sampling.top_p,
                min_p: sampling.min_p,
                top_n_logprobs: oairequest.top_logprobs.unwrap_or(1),
                frequency_penalty: sampling.frequency_penalty,
                presence_penalty: sampling.presence_penalty,
                repetition_penalty: oairequest.repetition_penalty,
                max_len: Some(max_len),
                stop_toks,
                logits_bias,
                n_choices: oairequest.n_choices,
                dry_params,
                seed: oairequest.seed.map(|seed| seed as u64),
                thinking_budget,
                serial,
            },
            response: tx,
            return_logprobs: oairequest.logprobs,
            is_streaming,
            suffix: None,
            constraint,
            tool_choice,
            tools,
            logits_processors: None,
            return_raw_logits: false,
            web_search_options: oairequest.web_search_options,
            enable_code_execution: oairequest.enable_code_execution,
            code_execution_permission: oairequest.code_execution_permission,
            code_execution_approval_notifier: None,
            agent_permission: oairequest.agent_permission,
            agent_approval_handler,
            agent_approval_notifier,
            session_id: oairequest.session_id,
            files: oairequest.files,
            max_tool_rounds: oairequest.max_tool_rounds,
            tool_dispatch_url,
            model_id,
            truncate_sequence: oairequest.truncate_sequence.unwrap_or(false),
            cache_salt: None,
            memory_namespaces: None,
            memory_banks: None,
            passes: oairequest
                .passes
                .or_else(|| {
                    (oairequest.loop_mode == Some(hanzo_engine::recurrence::LoopMode::Adaptive))
                        .then_some(hanzo_engine::recurrence::Passes::Adaptive)
                })
                .or_else(|| {
                    effective_policy
                        .loop_passes
                        .map(|p| hanzo_engine::recurrence::Passes::Count(usize::from(p)))
                }),
            session_memory: None,
            latent_edit: None,
            inference_policy: (!effective_policy.is_default()).then_some(effective_policy),
        })),
        is_streaming,
    ))
}

/// OpenAI-compatible chat completions endpoint handler.
#[utoipa::path(
    post,
    tag = "Hanzo",
    path = "/v1/chat/completions",
    request_body = ChatCompletionRequest,
    responses((status = 200, description = "Chat completions"))
)]
pub async fn chatcompletions(
    State(state): ExtractedState,
    Extension(agentic_defaults): Extension<AgenticDefaults>,
    kai: Option<Extension<crate::decisions::KaiExtension>>,
    Extension(defaults): Extension<Defaults>,
    headers: http::HeaderMap,
    body: Result<Json<ChatCompletionRequest>, JsonRejection>,
) -> axum::response::Response {
    let mut oairequest = match body {
        Ok(Json(oairequest)) => oairequest,
        Err(rejection) => {
            return ChatCompletionResponder::ValidationError(Box::new(ApiError::from(rejection)))
                .into_response()
        }
    };
    let (tx, mut rx) = create_response_channel(None);

    // Resolve before framing and normal project authorization. A real model
    // or configured alias named enso always takes precedence.
    if oairequest.model == "enso"
        && defaults.served_name_for_request("enso").as_deref() != Some("enso")
        && matches!(state.get_model_status("enso"), Ok(None))
    {
        if let Some(mode) = crate::local_enso::mode() {
            let safe_headers = crate::tenant::sanitize_ingress_headers(&headers);
            if let Err((status, body)) = crate::learning::resolve_and_authorize_inference_dispatch(
                &safe_headers,
                Some("enso"),
            ) {
                return (status, body).into_response();
            }
            let kai = kai.map(|x| x.0).unwrap_or_default();
            let Some(id) = crate::local_enso::pick(
                &oairequest,
                crate::local_enso::loaded(&state, "zen7"),
                crate::local_enso::loaded(&state, "zen7-coder"),
                mode,
                &kai,
            )
            .await
            else {
                return (StatusCode::SERVICE_UNAVAILABLE,Json(json!({"error":{"message":"Enso local route unavailable","code":"enso_unavailable"}}))).into_response();
            };
            oairequest.model = id;
        }
    }

    // Apply server-level default for max_tool_rounds (per-request value takes priority)
    oairequest.max_tool_rounds = oairequest
        .max_tool_rounds
        .or(agentic_defaults.max_tool_rounds);

    let request_permission = oairequest
        .agent_permission
        .or_else(|| oairequest.code_execution_permission.map(Into::into));
    oairequest.agent_permission = match (agentic_defaults.agent_permission, request_permission) {
        (Some(server_permission), Some(request_permission)) => {
            Some(server_permission.strictest(request_permission))
        }
        (Some(server_permission), None) => Some(server_permission),
        (None, permission) => permission,
    };
    oairequest.code_execution_permission = None;

    let is_streaming = oairequest.stream.unwrap_or(false);
    let structured_schema = match &oairequest.response_format {
        Some(ResponseFormat::JsonSchema { json_schema }) => Some(json_schema.schema.clone()),
        Some(ResponseFormat::JsonObject) => Some(json!({"type": "object"})),
        _ => None,
    };
    let mut framing = Framing {
        model: defaults.served_name_for_request(&oairequest.model),
        include_usage: oairequest
            .stream_options
            .as_ref()
            .and_then(|o| o.include_usage)
            .unwrap_or(false),
        single_call: oairequest.parallel_tool_calls == Some(false),
        structured: structured_schema.is_some(),
        structured_schema,
        memory_metering: None,
        served: None,
    };
    if matches!(oairequest.agent_permission, Some(AgentPermission::Ask)) && !is_streaming {
        return ChatCompletionResponder::ValidationError(Box::new(JsonError::new(
            "agent_permission \"ask\" requires stream=true over HTTP; approve or deny emitted requests with POST /v1/agent/approvals/{approval_id}.".to_string(),
        )))
        .into_response();
    }

    let agent_approval_handler = matches!(oairequest.agent_permission, Some(AgentPermission::Ask))
        .then(|| AgentToolApprovalHandler::from_async(agentic_defaults.approval_broker.callback()));
    let agent_approval_notifier =
        if is_streaming && matches!(oairequest.agent_permission, Some(AgentPermission::Ask)) {
            Some(agentic_defaults.approval_broker.notifier(tx.clone()))
        } else {
            None
        };

    // Strip caller-supplied identity headers at ingress when hosted gateway auth is configured
    // and the request does not carry a verified gateway credential.
    let headers = crate::tenant::sanitize_ingress_headers(&headers);

    let requested_model_id = if oairequest.model == "default" {
        None
    } else if !crate::tenant::is_internal_project_delta_sku(&oairequest.model) {
        Some(
            state
                .resolve_model_alias(&oairequest.model)
                .unwrap_or_else(|| oairequest.model.clone()),
        )
    } else {
        Some(oairequest.model.clone())
    };

    // Shared fail-closed direct-SKU guard & authorized project dispatch across all endpoints.
    let dispatch = match crate::learning::resolve_and_authorize_inference_dispatch(
        &headers,
        requested_model_id.as_deref(),
    ) {
        Ok(dispatch) => dispatch,
        Err((status, body)) => return (status, body).into_response(),
    };

    let model_id = dispatch.effective_model_id.clone();

    let validated_policy = match oairequest
        .inference_policy
        .unwrap_or_default()
        .merge_with_default(&defaults.inference_policy())
        .validate()
    {
        Ok(p) => p,
        Err(msg) => {
            return ChatCompletionResponder::ValidationError(Box::new(JsonError::new(msg)))
                .into_response();
        }
    };

    // Per-request tenant-isolated `.hmem` bank activation & metering (`memory_banks` JSON field
    // and/or `X-Hanzo-Memory-Banks` header). Fails closed (HTTP 404/400) if any requested bank ID
    // is invalid, not mounted, or unauthorized for the caller's tenant namespaces.
    let requested_memory_banks = match crate::memory_banks::parse_requested_memory_banks(
        oairequest.memory_banks.take().as_deref(),
        &headers,
    ) {
        Ok(banks) => banks,
        Err((status, body)) => return (status, body).into_response(),
    };
    let resolved_memory_banks = match crate::memory_banks::resolve_chat_memory_banks(
        &state,
        model_id.as_deref(),
        &headers,
        requested_memory_banks.as_deref(),
    ) {
        Ok(resolved) => resolved,
        Err((status, body)) => return (status, body).into_response(),
    };
    if let Some(ref resolved) = resolved_memory_banks {
        framing.memory_metering = Some(crate::shape::MemoryMeteringContext {
            banks: resolved.bank_ids.clone(),
            overlay_rev: resolved.overlay_rev,
        });
    }
    let scoped_memory_bank_keys = resolved_memory_banks
        .as_ref()
        .map(|r| r.scoped_bank_keys.clone());

    // Fail-closed capability admission for explicit execution modes (`speculative`,
    // `masked_diffusion`, `sparse_attention`), loop pass requests (`passes`), and selective
    // `adaptive_recurrence` before dispatching any inference work.
    let model_cfg = state.config(model_id.as_deref()).ok();
    let effective_passes = oairequest
        .passes
        .or_else(|| {
            (oairequest.loop_mode == Some(hanzo_engine::recurrence::LoopMode::Adaptive))
                .then_some(hanzo_engine::recurrence::Passes::Adaptive)
        })
        .or_else(|| {
            validated_policy
                .loop_passes
                .map(|p| hanzo_engine::recurrence::Passes::Count(usize::from(p)))
        });
    if let Some(ref cfg) = model_cfg {
        if let Err(msg) = crate::adaptive_inference::validate_execution_capabilities(
            model_id.as_deref().unwrap_or("default"),
            cfg,
            effective_passes,
            oairequest.adaptive_recurrence.as_ref(),
            oairequest.execution_mode,
            is_streaming,
        ) {
            return ChatCompletionResponder::ValidationError(Box::new(JsonError::new(msg)))
                .into_response();
        }
    }

    // Do not inject project or personal retrieval into an isolated history.
    if oairequest.session_memory.is_none() {
        // If the caller's authorized (org, project) — or authorized isolated eval_probe — has grounded
        // `.hmem` facts mounted, attach bounded untrusted retrieval evidence strictly as a
        // `user` reference turn (never a system prompt), skipping dense-only bindings cleanly.
        if let Some(ref pinned) = dispatch.binding {
            crate::learning::attach_project_memory_evidence(
                pinned,
                &state,
                model_id.as_deref(),
                &mut oairequest.messages,
            );
        }

        // If continuous learning is explicitly enabled and consented for this tenant, run Kai's
        // selective retrieval gate (strict no-op when disabled/unconsented or on Grid/trivial tasks).
        if let Either::Left(ref mut msgs) = oairequest.messages {
            let _ = crate::hmem_control::attach_kai_selective_memory_evidence(
                crate::hmem_control::global_hmem2_store(),
                &headers,
                msgs,
            );
        }
    }

    let requested_salt = oairequest.cache_salt.take();
    let adaptive_req = oairequest.adaptive_recurrence.take();
    let recovery_cfg = crate::hmem_control::AdaptiveRecoveryRequest::resolve(
        oairequest.adaptive_recovery.take().as_ref(),
    );
    let session_memory = match oairequest.session_memory.take() {
        None => None,
        Some(spec) => {
            if dispatch.binding.is_some()
                || adaptive_req.is_some()
                || recovery_cfg.enabled
                || oairequest.latent_edit.is_some()
                || requested_memory_banks.is_some()
                || oairequest.n_choices != 1
                || oairequest.tools.is_some()
                || oairequest.enable_code_execution
                || oairequest.web_search_options.is_some()
                || oairequest.files.is_some()
                || oairequest.session_id.is_some()
                || oairequest.logit_bias.is_some()
                || oairequest.truncate_sequence == Some(true)
                || is_streaming
            {
                return ChatCompletionResponder::ValidationError(Box::new(JsonError::new(
                    "session memory needs one non-streaming text request without tools, edits, retries, truncation or mounted banks".into(),
                ))).into_response();
            }
            let text = match &oairequest.messages {
                Either::Left(messages) => match messages.as_slice() {
                    [user] if user.role == "user" => user.content.as_deref(),
                    [system, user] if system.role == "system" && user.role == "user" => {
                        user.content.as_deref()
                    }
                    _ => None,
                },
                _ => None,
            };
            let Some(Either::Left(text)) = text else {
                return ChatCompletionResponder::ValidationError(Box::new(JsonError::new(
                    "session memory requires one user message and optional system text".into(),
                )))
                .into_response();
            };
            match spec.history(text) {
                Ok(history) => Some(history),
                Err(e) => {
                    return ChatCompletionResponder::ValidationError(Box::new(JsonError::new(
                        e.to_string(),
                    )))
                    .into_response()
                }
            }
        }
    };
    let requested_latent_edit = oairequest.latent_edit.take();
    let resolved_latent_edit = if let Some(ref le_req) = requested_latent_edit {
        match crate::latent_edit::resolve_chat_latent_edit(
            &state,
            &headers,
            le_req,
            model_id.as_deref(),
        )
        .await
        {
            Ok(plan) => Some(plan),
            Err((status, body)) => return (status, body).into_response(),
        }
    } else {
        None
    };
    let response_format_snapshot = oairequest.response_format.clone();

    // Conservative selective adaptive recurrence (#299/#313): always runs `L=1` baseline first,
    // evaluates measurable operational triggers, escalates to `L=2` (or experimental `L=3`) only
    // within `EscalationBudget`, and falls back cleanly to the exact `L=1` answer when the check
    // does not improve or budget is exceeded.
    if !is_streaming {
        if let (Some(adapt), Some(cfg)) = (adaptive_req.as_ref(), model_cfg.as_ref()) {
            // The model is loaded (it has a config). Read before the passes: `result` holds a
            // responder, which is not `Send`, so nothing may be awaited while it is live.
            framing.served = served(&state, model_id.as_deref()).await;
            let base_req = oairequest;
            let request_id = format!(
                "chatcmpl-adaptive-{}",
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_nanos())
                    .unwrap_or(0)
            );
            let result = crate::adaptive_inference::execute_served_adaptive_recurrence(
                &request_id,
                cfg,
                adapt,
                response_format_snapshot.as_ref(),
                |pass_override| {
                    let mut pass_req = base_req.clone();
                    pass_req.passes = Some(pass_override);
                    let state_c = state.clone();
                    let defaults_c = defaults.clone();
                    let headers_c = headers.clone();
                    let salt_c = requested_salt.clone();
                    let dispatch_c = dispatch.clone();
                    let model_id_c = model_id.clone();
                    let tool_url_c = agentic_defaults.tool_dispatch_url.clone();
                    let latent_edit_c = resolved_latent_edit.clone();
                    let memory_banks_c = scoped_memory_bank_keys.clone();
                    async move {
                        let (tx_pass, mut rx_pass) = create_response_channel(None);
                        let (mut req, _) = parse_request(
                            pass_req,
                            state_c.clone(),
                            &defaults_c,
                            tx_pass,
                            tool_url_c,
                            None,
                            None,
                        )
                        .await
                        .map_err(|e| handle_request_error(state_c.clone(), e))?;
                        if let Request::Normal(ref mut normal) = req {
                            normal.latent_edit = latent_edit_c;
                        }
                        crate::tenant::partition_for_headers(&mut req, &headers_c, salt_c);
                        crate::learning::apply_project_dispatch_to_request(&mut req, &dispatch_c);
                        if let Request::Normal(ref mut normal) = req {
                            normal.memory_banks = memory_banks_c;
                        }
                        send_request_with_model(&state_c, req, model_id_c.as_deref())
                            .await
                            .map_err(|e| handle_error(state_c.clone(), e.into()))?;
                        match process_non_streaming_response(&mut rx_pass, state_c).await {
                            ChatCompletionResponder::Json(resp) => Ok(resp),
                            other => Err(other),
                        }
                    }
                },
            )
            .await;

            let mut resp = match result {
                Ok(completed) => {
                    ChatCompletionResponder::Json(completed).into_framed_response(&framing)
                }
                Err(responder) => responder.into_framed_response(&framing),
            };
            crate::learning::attach_delta_attribution_headers(resp.headers_mut(), &dispatch);
            return resp;
        }
    }

    // Deterministic Adaptive Recovery Hook (strictly gated behind `recovery_cfg.enabled`,
    // default OFF so frozen benchmark / HMEM=OFF mode executes the exact untouched baseline path).
    if !is_streaming && recovery_cfg.enabled {
        framing.served = served(&state, model_id.as_deref()).await;
        let hook = hanzo_engine::adaptive_recovery::AdaptiveRecoveryHook::new(recovery_cfg);
        let base_max_tokens = oairequest.max_tokens.and_then(|v| usize::try_from(v).ok());
        let base_req = oairequest;
        let result = hook
            .execute_completion_with_recovery(base_max_tokens, |directive| {
                let mut attempt_req = base_req.clone();
                if let Some(dir) = directive {
                    attempt_req.presence_penalty = Some(
                        attempt_req
                            .presence_penalty
                            .unwrap_or(0.0)
                            .max(dir.presence_penalty),
                    );
                    if let Some(rec_max) = dir.recommended_max_tokens {
                        if let Ok(rec_i64) = i64::try_from(rec_max) {
                            attempt_req.max_tokens = Some(rec_i64);
                        }
                    }
                    if dir.force_close_think {
                        attempt_req.enable_thinking = Some(false);
                    }
                    if let Either::Left(ref mut msgs) = attempt_req.messages {
                        if let Ok(hint_content) =
                            serde_json::from_value::<crate::openai::MessageContent>(
                                serde_json::Value::String(dir.recovery_hint),
                            )
                        {
                            msgs.push(crate::openai::Message {
                                content: Some(hint_content),
                                role: "user".to_string(),
                                name: Some("adaptive_recovery".to_string()),
                                tool_calls: None,
                                tool_call_id: None,
                                reasoning_content: None,
                            });
                        }
                    }
                }
                let state_c = state.clone();
                let defaults_c = defaults.clone();
                let headers_c = headers.clone();
                let salt_c = requested_salt.clone();
                let dispatch_c = dispatch.clone();
                let model_id_c = model_id.clone();
                let tool_url_c = agentic_defaults.tool_dispatch_url.clone();
                let latent_edit_c = resolved_latent_edit.clone();
                let memory_banks_c = scoped_memory_bank_keys.clone();
                async move {
                    let (tx_r, mut rx_r) = create_response_channel(None);
                    let (mut req, _) = parse_request(
                        attempt_req,
                        state_c.clone(),
                        &defaults_c,
                        tx_r,
                        tool_url_c,
                        None,
                        None,
                    )
                    .await
                    .map_err(|e| handle_request_error(state_c.clone(), e))?;
                    if let Request::Normal(ref mut normal) = req {
                        normal.latent_edit = latent_edit_c;
                    }
                    crate::tenant::partition_for_headers(&mut req, &headers_c, salt_c);
                    crate::learning::apply_project_dispatch_to_request(&mut req, &dispatch_c);
                    if let Request::Normal(ref mut normal) = req {
                        normal.memory_banks = memory_banks_c;
                    }
                    send_request_with_model(&state_c, req, model_id_c.as_deref())
                        .await
                        .map_err(|e| handle_error(state_c.clone(), e.into()))?;
                    match process_non_streaming_response(&mut rx_r, state_c).await {
                        ChatCompletionResponder::Json(resp) => Ok(resp),
                        other => Err(other),
                    }
                }
            })
            .await;

        let mut resp = match result {
            Ok((completed, _report)) => {
                ChatCompletionResponder::Json(completed).into_framed_response(&framing)
            }
            Err(responder) => responder.into_framed_response(&framing),
        };
        crate::learning::attach_delta_attribution_headers(resp.headers_mut(), &dispatch);
        return resp;
    }

    // tool_dispatch_url is server-level only (not settable per-request via HTTP API) for security
    let (mut request, is_streaming) = match parse_request(
        oairequest,
        state.clone(),
        &defaults,
        tx,
        agentic_defaults.tool_dispatch_url,
        agent_approval_handler,
        agent_approval_notifier,
    )
    .await
    {
        Ok(x) => x,
        Err(e) => {
            let resp: ChatCompletionResponder = handle_request_error(state, e);
            return resp.into_response();
        }
    };
    if let Request::Normal(ref mut normal) = request {
        normal.latent_edit = resolved_latent_edit;
    }
    crate::tenant::partition_for_headers(&mut request, &headers, requested_salt);
    crate::learning::apply_project_dispatch_to_request(&mut request, &dispatch);
    if let Request::Normal(ref mut normal) = request {
        normal.memory_banks = scoped_memory_bank_keys;
        normal.session_memory = session_memory;
    }

    if let Err(e) = send_request_with_model(&state, request, model_id.as_deref()).await {
        return handle_error(state, e.into()).into_response();
    }
    framing.served = served(&state, model_id.as_deref()).await;

    let mut resp = if is_streaming {
        let stream_overlay_rev = framing
            .memory_metering
            .as_ref()
            .map(|m| m.overlay_rev)
            .or_else(|| {
                state
                    .list_memory_banks(model_id.as_deref())
                    .ok()
                    .filter(|s| s.active)
                    .map(|s| s.overlay_rev)
            });
        let on_chunk = crate::hmem_control::build_stream_recovery_callback(recovery_cfg);
        let mut r =
            ChatCompletionResponder::Sse(create_streamer(rx, state, on_chunk, None, framing))
                .into_response();
        crate::memory_banks::attach_memory_overlay_header(r.headers_mut(), stream_overlay_rev);
        r
    } else {
        process_non_streaming_response(&mut rx, state)
            .await
            .into_framed_response(&framing)
    };
    crate::learning::attach_delta_attribution_headers(resp.headers_mut(), &dispatch);
    resp
}

/// `served_identity` of the model that answers `model_id`, once the request has reached it: the
/// digests it measured at load. Absent when it measured none.
async fn served(state: &Hanzo, model_id: Option<&str>) -> Option<Value> {
    let digests = state.served_digests(model_id).await.ok()?;
    Some(shape::served_identity(&digests))
}

/// Handle route / generation errors and logging them.
pub fn handle_error(
    state: SharedState,
    e: Box<dyn std::error::Error + Send + Sync + 'static>,
) -> ChatCompletionResponder {
    handle_completion_error(state, e)
}

/// Creates a SSE streamer for chat completions with optional callbacks. `framing` sets the served
/// model id, where usage goes (`include_usage`), and whether only the first tool call is kept.
pub fn create_streamer(
    rx: Receiver<Response>,
    state: SharedState,
    on_chunk: Option<ChatCompletionOnChunkCallback>,
    on_done: Option<ChatCompletionOnDoneCallback>,
    framing: Framing,
) -> Sse<KeepAliveStream<ChatCompletionStreamer>> {
    let streamer = base_create_streamer(rx, state, on_chunk, on_done, framing);
    Sse::new(streamer).keep_alive(keep_alive())
}

/// Process non-streaming chat completion responses.
pub async fn process_non_streaming_response(
    rx: &mut Receiver<Response>,
    state: SharedState,
) -> ChatCompletionResponder {
    let mut tool_call_records = Vec::new();
    let mut pending_args = std::collections::HashMap::new();
    let mut files: Vec<hanzo_engine::File> = Vec::new();

    loop {
        match rx.recv().await {
            Some(Response::AgenticToolCallProgress {
                round,
                tool_name,
                phase,
            }) => record_agentic_progress(
                &mut tool_call_records,
                &mut pending_args,
                round,
                &tool_name,
                &phase,
            ),
            Some(Response::AgenticToolApprovalRequired { .. }) => {
                return ChatCompletionResponder::ValidationError(Box::new(JsonError::new(
                    "code execution approval requires a streaming HTTP request.".to_string(),
                )));
            }
            Some(Response::File(file)) => {
                if files.len() < MAX_FILES_PER_RESPONSE {
                    files.push(file);
                } else {
                    tracing::warn!(
                        "MAX_FILES_PER_RESPONSE ({MAX_FILES_PER_RESPONSE}) reached; remaining files are fetchable via /v1/files/{{id}}",
                    );
                }
            }
            Some(Response::Done(response)) => {
                if !files.is_empty() {
                    stamp_file_ids(&mut tool_call_records, &files);
                }
                let mut response = attach_agentic_tool_calls(response, tool_call_records);
                if !files.is_empty() {
                    response.files = Some(files);
                }
                return match_responses(state, Response::Done(response));
            }
            Some(Response::ModelError(msg, response)) => {
                if !files.is_empty() {
                    stamp_file_ids(&mut tool_call_records, &files);
                }
                let mut response = attach_agentic_tool_calls(response, tool_call_records);
                if !files.is_empty() {
                    response.files = Some(files);
                }
                return match_responses(state, Response::ModelError(msg, response));
            }
            Some(response) => return match_responses(state, response),
            None => {
                let error = anyhow::Error::msg("No response received from the model.");
                return handle_error(state, error.into());
            }
        }
    }
}

/// Matches and processes different types of model responses into appropriate chat completion responses.
pub fn match_responses(state: SharedState, response: Response) -> ChatCompletionResponder {
    match shape::from_engine(&state, response) {
        Response::InternalError(e) => {
            Hanzo::maybe_log_error(state, &*e);
            ChatCompletionResponder::InternalError(e)
        }
        Response::ModelError(msg, response) => {
            Hanzo::maybe_log_error(state.clone(), &ModelErrorMessage(msg.to_string()));
            Hanzo::maybe_log_response(state, &response);
            ChatCompletionResponder::ModelError(msg, response)
        }
        Response::ValidationError(e) => ChatCompletionResponder::ValidationError(e),
        Response::Done(response) => {
            Hanzo::maybe_log_response(state, &response);
            ChatCompletionResponder::Json(response)
        }
        Response::Chunk(_) => unreachable!(),
        Response::CompletionDone(_) => unreachable!(),
        Response::CompletionModelError(_, _) => unreachable!(),
        Response::CompletionChunk(_) => unreachable!(),
        Response::ImageGeneration(_) => unreachable!(),
        Response::Speech { .. } => unreachable!(),
        Response::Frames { .. } => unreachable!(),
        Response::Transcription { .. } => unreachable!(),
        Response::Raw { .. } => unreachable!(),
        Response::Embeddings { .. } => unreachable!(),
        Response::AgenticToolCallProgress { .. } => unreachable!(),
        Response::AgenticToolApprovalRequired { .. } => unreachable!(),
        Response::File(_) => unreachable!(),
    }
}

#[cfg(test)]
mod served_identity_tests {
    use super::*;

    fn finished(content: &str) -> ChatCompletionResponse {
        ChatCompletionResponse {
            id: "1".into(),
            choices: vec![hanzo_engine::Choice {
                finish_reason: "stop".into(),
                index: 0,
                message: hanzo_engine::ResponseMessage {
                    content: Some(content.into()),
                    role: "assistant".into(),
                    tool_calls: None,
                    reasoning_content: None,
                },
                logprobs: None,
            }],
            created: 1,
            model: "engine-id".into(),
            system_fingerprint: "local".into(),
            object: "chat.completion".into(),
            usage: hanzo_engine::Usage::default(),
            agentic_tool_calls: None,
            files: None,
            session_id: None,
        }
    }

    async fn read(response: axum::response::Response) -> Value {
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        serde_json::from_slice(&bytes).unwrap()
    }

    #[tokio::test]
    async fn a_finished_chat_body_states_who_served_it_at_the_top_level() {
        let served = shape::served_identity(&hanzo_engine::ServedDigests {
            checkpoint_sha256: "ab".repeat(32),
            adapter_sha256: Some("cd".repeat(32)),
            binary_sha256: Some("ef".repeat(32)),
        });
        let framing = Framing {
            served: Some(served.clone()),
            ..Framing::default()
        };
        let body =
            read(ChatCompletionResponder::Json(finished("hi")).into_framed_response(&framing))
                .await;
        assert_eq!(body["served_identity"], served);
        assert_eq!(body["choices"][0]["message"]["content"], "hi");
        assert_eq!(body["usage"]["completion_tokens"], 0);
    }

    #[tokio::test]
    async fn a_chat_body_the_engine_did_not_measure_has_no_served_identity() {
        let framed =
            ChatCompletionResponder::Json(finished("hi")).into_framed_response(&Framing::default());
        assert!(read(framed).await.get("served_identity").is_none());
        let plain = ChatCompletionResponder::Json(finished("hi")).into_response();
        assert!(read(plain).await.get("served_identity").is_none());
    }

    #[tokio::test]
    async fn an_answer_that_is_not_the_json_asked_for_still_states_who_served_it() {
        let served = shape::served_identity(&hanzo_engine::ServedDigests {
            checkpoint_sha256: "ab".repeat(32),
            adapter_sha256: None,
            binary_sha256: None,
        });
        let framing = Framing {
            structured: true,
            served: Some(served.clone()),
            ..Framing::default()
        };
        let body = read(
            ChatCompletionResponder::Json(finished("not json")).into_framed_response(&framing),
        )
        .await;
        assert_eq!(body["partial_response"]["served_identity"], served);
    }
}

#[cfg(test)]
mod nano_tools_tests {
    use super::*;

    #[test]
    fn suppresses_auto_tools_only_for_zen6_nano() {
        assert!(should_suppress_nano_tools(
            "zen6-nano",
            None,
            &[],
            Some(&ToolChoice::Auto),
            None,
        ));
        assert!(should_suppress_nano_tools(
            "default",
            None,
            &["/Users/user/.hanzo/models/zen6-nano".to_string()],
            None,
            None,
        ));
        assert!(!should_suppress_nano_tools(
            "zen6-flash",
            None,
            &["zen6-flash".to_string()],
            Some(&ToolChoice::Auto),
            None,
        ));
        assert!(!should_suppress_nano_tools(
            "zen6-nano",
            None,
            &[],
            Some(&ToolChoice::Auto),
            Some("1"),
        ));
    }

    #[test]
    fn sanitizes_codex_harness_wrappers_for_zen6_nano() {
        use crate::openai::{Message, MessageContent};

        let msg = |role: &str, text: &str| Message {
            content: Some(MessageContent::from_text(text.to_string())),
            role: role.to_string(),
            name: None,
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        };
        let cleaned = sanitize_nano_messages(vec![
            msg("system", "You are Codex."),
            msg("developer", "<skills_instructions>\n..."),
            msg(
                "user",
                "<environment_context>\n  <cwd>/Users/a</cwd>\n</environment_context>",
            ),
            msg("user", "hi"),
            msg("assistant", "Hello!"),
            msg("user", "4+4"),
        ]);
        assert_eq!(cleaned.len(), 3);
        assert_eq!(cleaned[0].role, "user");
        assert_eq!(cleaned[1].role, "assistant");
        assert_eq!(cleaned[2].role, "user");
    }

    #[test]
    fn multiturn_zen7_tool_replay_deserializes_edge_cases() {
        use crate::openai::Message;

        // Covers #192 fixtures: multiple calls, omitted type, object/null/string arguments,
        // `reasoning` alias, null content on assistant/tool, empty tool_calls array, orphan tool result.
        let payload = serde_json::json!([
            {"role": "user", "content": "Run two tools"},
            {
                "role": "assistant",
                "content": null,
                "reasoning": "Calling both tools now.",
                "tool_calls": [
                    {
                        "id": "call_a",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": "{\"city\":\"Tokyo\"}"}
                    },
                    {
                        "id": "call_b",
                        "function": {"name": "list_files", "arguments": {"path": "/tmp"}}
                    },
                    {
                        "id": "call_c",
                        "function": {"name": "ping", "arguments": null}
                    }
                ]
            },
            {"role": "tool", "tool_call_id": "call_a", "name": "get_weather", "content": "{\"temp\":22}"},
            {"role": "tool", "tool_call_id": "call_orphan", "content": null},
            {"role": "assistant", "content": null, "tool_calls": []}
        ]);

        let msgs: Vec<Message> = serde_json::from_value(payload)
            .expect("multi-turn Zen 7 tool replay payload must deserialize cleanly");
        assert_eq!(msgs.len(), 5);
        assert_eq!(
            msgs[1].reasoning_content.as_deref(),
            Some("Calling both tools now.")
        );
        let calls = msgs[1].tool_calls.as_ref().unwrap();
        assert_eq!(calls.len(), 3);
        assert_eq!(calls[0].function.arguments, r#"{"city":"Tokyo"}"#);
        assert_eq!(calls[1].function.arguments, r#"{"path":"/tmp"}"#);
        assert_eq!(calls[2].function.arguments, "{}");
        assert_eq!(msgs[3].tool_call_id.as_deref(), Some("call_orphan"));
        assert!(msgs[3].content.is_none());
        assert!(msgs[4].tool_calls.as_ref().unwrap().is_empty());
    }

    #[test]
    fn agent_lifecycle_3plus_turns_streamed_parallel_cancellation_and_malformed() {
        use crate::openai::ChatCompletionRequest;

        // Reassemble streamed tool-call argument chunks for parallel calls
        let streamed_a = [r#"{"city":"#, r#""Tokyo""#, r#","unit":"c"}"#].concat();
        let streamed_b = [r#"{"path":"#, r#""/var/log"}"#].concat();

        let req_json = serde_json::json!({
            "model": "zen7",
            "stream": true,
            "messages": [
                {"role": "system", "content": "You are a coding agent."},
                {"role": "user", "content": "Check weather and logs."},
                // Turn 1: parallel tool calls with distinct IDs + reasoning alias + null content
                {
                    "role": "assistant",
                    "content": null,
                    "reasoning": "Dispatching parallel calls.",
                    "tool_calls": [
                        {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": streamed_a}},
                        {"id": "call_2", "function": {"name": "read_dir", "arguments": streamed_b}}
                    ]
                },
                {"role": "tool", "tool_call_id": "call_1", "name": "get_weather", "content": "{\"temp\":22}"},
                {"role": "tool", "tool_call_id": "call_2", "name": "read_dir", "content": "[\"a.log\"]"},
                // Mid-stream cancellation (assistant with null content and no tool_calls) + context reuse
                {"role": "assistant", "content": null},
                {"role": "user", "content": "Retry with malformed args."},
                // Turn 2: malformed JSON string + object args + null args + orphan tool result
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"id": "call_3", "type": "function", "function": {"name": "bad_json", "arguments": "{broken"}},
                        {"id": "call_4", "type": "function", "function": {"name": "obj_args", "arguments": {"k": 1}}},
                        {"id": "call_5", "type": "function", "function": {"name": "null_args", "arguments": null}}
                    ]
                },
                {"role": "tool", "tool_call_id": "call_3", "content": "err: invalid json"},
                {"role": "tool", "tool_call_id": "call_orphan", "content": null},
                // Turn 3: final tool call + result
                {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [
                        {"id": "call_6", "type": "function", "function": {"name": "finish", "arguments": "{\"status\":\"ok\"}"}}
                    ]
                },
                {"role": "tool", "tool_call_id": "call_6", "content": "completed"}
            ]
        });

        let req: ChatCompletionRequest = serde_json::from_value(req_json)
            .expect("3-turn agent lifecycle ChatCompletionRequest must deserialize without error");
        let msgs = req.messages.left().expect("message list");
        assert_eq!(msgs.len(), 12);
        // Verify Turn 1 parallel IDs & streamed arguments preserved
        let t1_calls = msgs[2].tool_calls.as_ref().unwrap();
        assert_eq!(t1_calls.len(), 2);
        assert_eq!(t1_calls[0].id.as_deref(), Some("call_1"));
        assert_eq!(
            t1_calls[0].function.arguments,
            r#"{"city":"Tokyo","unit":"c"}"#
        );
        assert_eq!(t1_calls[1].id.as_deref(), Some("call_2"));
        assert_eq!(t1_calls[1].function.arguments, r#"{"path":"/var/log"}"#);
        // Verify mid-stream cancellation preserved
        assert_eq!(msgs[5].role, "assistant");
        assert!(msgs[5].content.is_none());
        assert!(msgs[5].tool_calls.is_none());
        // Verify Turn 2 malformed/object/null args deserialized cleanly
        let t2_calls = msgs[7].tool_calls.as_ref().unwrap();
        assert_eq!(t2_calls[0].function.arguments, "{broken");
        assert_eq!(t2_calls[1].function.arguments, r#"{"k":1}"#);
        assert_eq!(t2_calls[2].function.arguments, "{}");
        // Verify Turn 3 tool_call_id preserved
        assert_eq!(msgs[11].tool_call_id.as_deref(), Some("call_6"));
    }

    #[test]
    fn structured_response_format_disables_default_thinking_unless_explicit() {
        let json_obj = ResponseFormat::JsonObject;
        let json_schema = ResponseFormat::JsonSchema {
            json_schema: JsonSchemaResponseFormat {
                name: "out".to_string(),
                schema: serde_json::json!({"type": "object"}),
            },
        };
        let text = ResponseFormat::Text;
        let grm = Grammar::Regex("[0-9]+".to_string());

        // Implicit thinking defaults to Some(false) for JsonObject, JsonSchema, and Grammar.
        assert_eq!(
            resolve_structured_thinking(None, None, false, None, Some(&json_obj)),
            Some(false)
        );
        assert_eq!(
            resolve_structured_thinking(Some(true), None, false, None, Some(&json_schema)),
            Some(false)
        );
        assert_eq!(
            resolve_structured_thinking(None, None, false, Some(&grm), None),
            Some(false)
        );

        // Explicit caller enable_thinking=true or reasoning_effort is preserved.
        assert_eq!(
            resolve_structured_thinking(Some(true), Some(true), false, None, Some(&json_obj)),
            Some(true)
        );
        assert_eq!(
            resolve_structured_thinking(Some(true), None, true, None, Some(&json_schema)),
            Some(true)
        );

        // Plain Text / None preserves template default.
        assert_eq!(
            resolve_structured_thinking(Some(true), None, false, None, Some(&text)),
            Some(true)
        );
        assert_eq!(
            resolve_structured_thinking(None, None, false, None, None),
            None
        );
    }

    #[test]
    fn multi_round_out_of_order_tool_results_mixed_outcomes_and_parallel_flag() {
        use crate::openai::ChatCompletionRequest;

        let req_json = serde_json::json!({
            "model": "zen7",
            "parallel_tool_calls": true,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "quote_card",
                    "strict": true,
                    "schema": {
                        "type": "object",
                        "properties": {
                            "symbol": {"type": "string"},
                            "price": {"type": "number"},
                            "stance": {"type": "string", "enum": ["bull", "bear", "neutral"]}
                        },
                        "required": ["symbol", "price", "stance"],
                        "additionalProperties": false
                    }
                }
            },
            "messages": [
                {"role": "user", "content": "Fetch AAPL and USD/EUR in parallel, then summarize."},
                {
                    "role": "assistant",
                    "content": null,
                    "reasoning_content": "Dispatching both lookups concurrently.",
                    "tool_calls": [
                        {"id": "call_quote_1", "type": "function", "function": {"name": "get_quote", "arguments": "{\"symbol\":\"AAPL\"}"}},
                        {"id": "call_fx_2", "type": "function", "function": {"name": "get_fx_rate", "arguments": "{\"base\":\"USD\",\"quote\":\"EUR\"}"}}
                    ]
                },
                {"role": "tool", "tool_call_id": "call_fx_2", "name": "get_fx_rate", "content": "{\"error\":\"upstream timeout\"}"},
                {"role": "tool", "tool_call_id": "call_quote_1", "name": "get_quote", "content": "{\"symbol\":\"AAPL\",\"price\":225.5}"}
            ]
        });

        let req: ChatCompletionRequest = serde_json::from_value(req_json)
            .expect("out-of-order parallel tool results + strict json_schema must deserialize");
        assert_eq!(req.parallel_tool_calls, Some(true));
        assert!(matches!(
            req.response_format,
            Some(crate::openai::ResponseFormat::JsonSchema { .. })
        ));
        let msgs = req.messages.left().expect("messages");
        assert_eq!(msgs.len(), 4);
        assert_eq!(msgs[2].tool_call_id.as_deref(), Some("call_fx_2"));
        assert_eq!(msgs[3].tool_call_id.as_deref(), Some("call_quote_1"));
    }
}

fn resolve_structured_thinking(
    template_enable_thinking: Option<bool>,
    explicit_enable_thinking: Option<bool>,
    has_explicit_reasoning_effort: bool,
    grammar: Option<&Grammar>,
    response_format: Option<&ResponseFormat>,
) -> Option<bool> {
    let has_structured_constraint = grammar.is_some()
        || matches!(
            response_format,
            Some(ResponseFormat::JsonObject | ResponseFormat::JsonSchema { .. })
        );
    if has_structured_constraint
        && explicit_enable_thinking.is_none()
        && !has_explicit_reasoning_effort
    {
        Some(false)
    } else {
        template_enable_thinking
    }
}
