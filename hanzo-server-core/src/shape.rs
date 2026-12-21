//! What the client reads back: usage details, the `timings` object, the served model id, who
//! served it, `stream_options.include_usage` framing, and one tool call when parallel calls are
//! off.

use std::collections::{HashMap, HashSet};

use hanzo_engine::{ChatCompletionChunkResponse, ChatCompletionResponse, Hanzo, Response, Usage};
use serde::Serialize;
use serde_json::{json, Value};

/// Request-scoped `.hmem` metering context resolved before inference dispatch.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MemoryMeteringContext {
    pub banks: Vec<String>,
    pub overlay_rev: u32,
}

/// Resolve the pipeline that answered. Its loader name may be a local path,
/// while the model registry advertises the configured alias as its primary ID.
pub(crate) fn from_engine(state: &Hanzo, response: Response) -> Response {
    registered(response, |name| state.resolve_model_alias(name))
}

fn registered(mut response: Response, resolve: impl FnOnce(&str) -> Option<String>) -> Response {
    let name = match &mut response {
        Response::Done(r) | Response::ModelError(_, r) => &mut r.model,
        Response::CompletionDone(r) | Response::CompletionModelError(_, r) => &mut r.model,
        Response::Chunk(r) => &mut r.model,
        Response::CompletionChunk(r) => &mut r.model,
        _ => return response,
    };
    if let Some(id) = resolve(name) {
        *name = id;
    }
    response
}

/// Per-request settings for how responses are written.
#[derive(Debug, Clone, Default)]
pub struct Framing {
    /// The model id every response carries (`--served-model-name`); `None` keeps the engine's.
    pub model: Option<String>,
    /// `stream_options.include_usage`.
    pub include_usage: bool,
    /// `parallel_tool_calls: false`: only the first tool call is kept.
    pub single_call: bool,
    /// `response_format` asked for JSON: an answer that is not JSON is an error, not a 200.
    pub structured: bool,
    /// Optional JSON Schema from `response_format` (`json_schema` or `json_object`) validated
    /// against the finalized JSON content on both streaming and non-streaming responses.
    pub structured_schema: Option<Value>,
    /// Optional per-request `.hmem` memory bank metering context (`x_hanzo_memory_usage`).
    pub memory_metering: Option<MemoryMeteringContext>,
    /// `served_identity`: who served the request, stamped on the response that ends it; `None`
    /// leaves the key out.
    pub served: Option<Value>,
}

impl Framing {
    /// A finished chat body as the client reads it: usage details, `timings`,
    /// `x_hanzo_memory_usage` when `.hmem` banks are metered, `served_identity`.
    pub fn body<T: Serialize>(&self, response: &T, u: &Usage) -> Value {
        let mut out = body_with_framing(response, u, self);
        self.stamp(&mut out);
        out
    }

    fn stamp(&self, out: &mut Value) {
        if let Some(served) = &self.served {
            out["served_identity"] = served.clone();
        }
    }

    /// A finished chat response: the served model id, and one tool call when parallel calls
    /// are off.
    pub fn finish(&self, response: &mut ChatCompletionResponse) {
        FirstCall::new(self.single_call).response(response);
        if let Some(model) = &self.model {
            response.model = model.clone();
        }
    }

    /// Why a finished response is not the JSON `response_format` asked for, if it is not.
    pub fn unstructured(&self, response: &ChatCompletionResponse) -> Option<String> {
        if !self.structured && self.structured_schema.is_none() {
            return None;
        }
        response.choices.iter().find_map(|choice| {
            verdict(
                choice.message.content.as_deref(),
                choice.message.reasoning_content.is_some(),
                choice
                    .message
                    .tool_calls
                    .as_ref()
                    .is_some_and(|c| !c.is_empty()),
                Some(choice.finish_reason.as_str()),
                self.structured_schema.as_ref(),
            )
        })
    }
}

/// Errors about a `response_format` answer start with this, and are the model's failure, not
/// the server's.
pub const STRUCTURED_FAILED: &str = "structured output";

/// Why one choice is not the JSON asked for. A tool call answers in place of the JSON; a stop at
/// the token limit is an unfinished document whatever its prefix parses as; reasoning is never
/// promoted to the answer.
fn verdict(
    content: Option<&str>,
    reasoned: bool,
    called: bool,
    finish: Option<&str>,
    schema: Option<&Value>,
) -> Option<String> {
    if called {
        return None;
    }
    if finish == Some("length") {
        return Some(format!(
            "{STRUCTURED_FAILED} is incomplete: the token limit ended it before the JSON closed"
        ));
    }
    let content = content.map(str::trim).filter(|c| !c.is_empty());
    let Some(content) = content else {
        return Some(if reasoned {
            format!("{STRUCTURED_FAILED} is missing: the model wrote only reasoning, no answer")
        } else {
            format!("{STRUCTURED_FAILED} is missing: the model wrote no answer")
        });
    };
    if let Err(e) = serde_json::from_str::<Value>(content) {
        return Some(format!("{STRUCTURED_FAILED} is not valid JSON: {e}"));
    }
    if let Some(schema) = schema {
        if let Err(err) = hanzo_engine::validate_structured_json(Some(content), schema) {
            return Some(format!("{STRUCTURED_FAILED} schema mismatch: {err}"));
        }
    }
    None
}

/// Reads a stream the way [`Framing::unstructured`] reads a finished body: what each choice
/// sent, judged once every choice has finished.
#[derive(Debug, Default)]
pub struct Structured {
    on: bool,
    schema: Option<Value>,
    content: HashMap<usize, String>,
    reasoned: HashSet<usize>,
    called: HashSet<usize>,
    finished: HashMap<usize, String>,
}

impl Structured {
    pub fn new(on: bool) -> Self {
        Self::with_schema(on, None)
    }

    pub fn with_schema(on: bool, schema: Option<Value>) -> Self {
        Self {
            on: on || schema.is_some(),
            schema,
            ..Self::default()
        }
    }

    /// One chunk in; the failure out once the last choice has finished and its answer is not
    /// the JSON asked for.
    pub fn chunk(&mut self, chunk: &ChatCompletionChunkResponse) -> Option<String> {
        if !self.on {
            return None;
        }
        for choice in &chunk.choices {
            let at = choice.index;
            if let Some(text) = &choice.delta.content {
                self.content.entry(at).or_default().push_str(text);
            }
            if choice.delta.reasoning_content.is_some() {
                self.reasoned.insert(at);
            }
            if choice
                .delta
                .tool_calls
                .as_ref()
                .is_some_and(|c| !c.is_empty())
            {
                self.called.insert(at);
            }
            if let Some(reason) = &choice.finish_reason {
                self.finished.insert(at, reason.clone());
            }
        }
        if chunk.choices.is_empty() || !chunk.choices.iter().all(|c| c.finish_reason.is_some()) {
            return None;
        }
        self.finished.iter().find_map(|(at, reason)| {
            verdict(
                self.content.get(at).map(String::as_str),
                self.reasoned.contains(at),
                self.called.contains(at),
                Some(reason.as_str()),
                self.schema.as_ref(),
            )
        })
    }
}

/// `served_identity` for a response the engine served: its checkpoint, the adapter when a
/// registered SKU or `+` stack served it, and the executable.
pub fn served_identity(digests: &hanzo_engine::ServedDigests) -> Value {
    json!({ "engine": digests })
}

/// Chat and completions usage: the engine's counters, plus
/// `completion_tokens_details.reasoning_tokens` always and `prompt_tokens_details.cached_tokens`
/// when the prompt cache covered some of the prompt.
pub fn usage(u: &Usage) -> Value {
    let mut out = json!(u);
    if u.cached_prompt_tokens > 0 {
        out["prompt_tokens_details"] = json!({ "cached_tokens": u.cached_prompt_tokens });
    }
    out["completion_tokens_details"] = json!({ "reasoning_tokens": u.reasoning_tokens });
    out
}

fn round3(x: f64) -> f64 {
    (x * 1000.0).round() / 1000.0
}

/// The `timings` object. `prompt_n` counts the prompt tokens actually
/// processed (the cached ones are `cache_n`); the draft counts appear when a proposer drafted.
pub fn timings(u: &Usage) -> Value {
    let prompt_n = u.prompt_tokens.saturating_sub(u.cached_prompt_tokens);
    let prompt_ms = round3(f64::from(u.total_prompt_time_sec) * 1000.0);
    let predicted_ms = round3(f64::from(u.total_completion_time_sec) * 1000.0);
    let rate = |n: usize, ms: f64| {
        if ms > 0.0 && n > 0 {
            round3(n as f64 / (ms / 1000.0))
        } else {
            0.0
        }
    };
    let mut out = json!({
        "prompt_n": prompt_n,
        "predicted_n": u.completion_tokens,
        "prompt_ms": prompt_ms,
        "predicted_ms": predicted_ms,
        "prompt_per_second": rate(prompt_n, prompt_ms),
        "predicted_per_second": rate(u.completion_tokens, predicted_ms),
        "cache_n": u.cached_prompt_tokens,
    });
    if u.draft_tokens > 0 {
        out["draft_n"] = json!(u.draft_tokens);
        out["draft_n_accepted"] = json!(u.draft_accepted);
    }
    if let Some(ref lt) = u.loop_telemetry {
        out["loop"] = json!(lt);
    }
    if let Some(ref exec) = u.execution {
        out["execution"] = json!(exec);
    }
    if let Some(ref run) = u.run {
        out["run"] = json!(run);
    }
    if let Some(ref le) = u.latent_edit {
        out["latent_edit"] = json!(le);
    }
    out
}

/// Build the per-request `x_hanzo_memory_usage` metering payload when `.hmem` banks were
/// requested or activated on the pinned MVCC overlay snapshot.
pub fn memory_usage(
    request_id: &str,
    u: &Usage,
    metering: Option<&MemoryMeteringContext>,
) -> Option<hanzo_engine::memory::MemoryUsageTelemetry> {
    let overlay_rev = u
        .memory_overlay_rev
        .or_else(|| metering.map(|m| m.overlay_rev))?;
    let banks = if !u.memory_active_banks.is_empty() {
        u.memory_active_banks.clone()
    } else if let Some(m) = metering {
        m.banks.clone()
    } else {
        return None;
    };
    if banks.is_empty() && metering.is_none() {
        return None;
    }
    Some(hanzo_engine::memory::MemoryUsageTelemetry {
        banks,
        overlay_rev,
        prompt_tokens: u.prompt_tokens,
        completion_tokens: u.completion_tokens,
        request_id: request_id.to_string(),
    })
}

/// A finished chat or completions body: its `usage` rendered with details, `timings`, and
/// optional `x_hanzo_memory_usage` telemetry when `.hmem` banks were active.
pub fn body<T: Serialize>(response: &T, u: &Usage) -> Value {
    body_with_metering(response, u, None)
}

/// A finished chat or completions body with explicit request framing (`memory_metering`).
pub fn body_with_framing<T: Serialize>(response: &T, u: &Usage, framing: &Framing) -> Value {
    body_with_metering(response, u, framing.memory_metering.as_ref())
}

fn body_with_metering<T: Serialize>(
    response: &T,
    u: &Usage,
    metering: Option<&MemoryMeteringContext>,
) -> Value {
    let mut out = json!(response);
    out["usage"] = usage(u);
    out["timings"] = timings(u);
    let req_id = out["id"].as_str().unwrap_or("");
    if let Some(mu) = memory_usage(req_id, u, metering) {
        out["x_hanzo_memory_usage"] = json!(mu);
    }
    out
}

/// Frames one streamed chunk. The chunk that carries the usage gets
/// `timings` and `served_identity` (and `x_hanzo_memory_usage` when `.hmem` banks are metered).
/// Without `include_usage` no chunk carries `usage`; with it every chunk carries
/// `"usage": null`, and the usage goes in a chunk of its own with no choices, returned second,
/// to be sent just before `[DONE]`; it carries `served_identity` too.
pub fn chunk<T: Serialize>(
    chunk: &T,
    u: Option<&Usage>,
    framing: &Framing,
) -> (Value, Option<Value>) {
    let mut out = json!(chunk);
    if let Some(model) = &framing.model {
        out["model"] = json!(model);
    }
    if let Some(object) = out.as_object_mut() {
        object.remove("usage");
    }
    let req_id = out["id"].as_str().unwrap_or("").to_string();
    let mem_usage = u.and_then(|u| memory_usage(&req_id, u, framing.memory_metering.as_ref()));
    if let Some(u) = u {
        out["timings"] = timings(u);
        framing.stamp(&mut out);
    }
    if !framing.include_usage {
        if let Some(mu) = mem_usage {
            out["x_hanzo_memory_usage"] = json!(mu);
        }
        return (out, None);
    }
    out["usage"] = Value::Null;
    let tail = u.map(|u| {
        let mut tail_val = json!({
            "id": out["id"],
            "object": out["object"],
            "created": out["created"],
            "model": out["model"],
            "system_fingerprint": out["system_fingerprint"],
            "choices": [],
            "usage": usage(u),
            "timings": timings(u),
        });
        if let Some(mu) = mem_usage {
            tail_val["x_hanzo_memory_usage"] = json!(mu);
        }
        framing.stamp(&mut tail_val);
        tail_val
    });
    (out, tail)
}

/// Keeps only each choice's first tool call when parallel calls are off. A stream sends a call
/// whole in one delta, so every call after a choice's first is dropped.
#[derive(Debug, Default)]
pub struct FirstCall {
    on: bool,
    seen: HashSet<usize>,
}

impl FirstCall {
    pub fn new(on: bool) -> Self {
        Self {
            on,
            seen: HashSet::new(),
        }
    }

    /// A finished response: each choice keeps its first call.
    pub fn response(&self, response: &mut ChatCompletionResponse) {
        if !self.on {
            return;
        }
        for choice in &mut response.choices {
            if let Some(calls) = &mut choice.message.tool_calls {
                calls.truncate(1);
            }
        }
    }

    /// A streamed chunk: the first call a choice sends goes through, later ones are dropped.
    pub fn chunk(&mut self, chunk: &mut ChatCompletionChunkResponse) {
        if !self.on {
            return;
        }
        for choice in &mut chunk.choices {
            let Some(calls) = &mut choice.delta.tool_calls else {
                continue;
            };
            if self.seen.insert(choice.index) {
                calls.truncate(1);
            } else {
                calls.clear();
            }
            if calls.is_empty() {
                choice.delta.tool_calls = None;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use hanzo_engine::{CalledFunction, ChunkChoice, Delta, ToolCallResponse, ToolCallType};

    use super::*;

    fn usage_of(prompt: usize, cached: usize, completion: usize) -> Usage {
        Usage {
            prompt_tokens: prompt,
            cached_prompt_tokens: cached,
            completion_tokens: completion,
            total_tokens: prompt + completion,
            total_prompt_time_sec: 0.5,
            total_completion_time_sec: 2.0,
            reasoning_tokens: 7,
            ..Usage::default()
        }
    }

    #[test]
    fn timings_and_usage_carry_the_run_record_when_there_is_one() {
        use hanzo_engine::run_record::{ChoiceRun, RunRecord};
        let mut u = usage_of(3, 0, 2);
        assert!(timings(&u).get("run").is_none());
        assert!(usage(&u).get("run").is_none());

        u.run = RunRecord::of_choices(&[ChoiceRun::of(0, &[1, 2, 3, 4, 5], 3)]);
        let want = json!(u.run);
        assert_eq!(timings(&u)["run"], want);
        assert_eq!(usage(&u)["run"], want);
        assert_eq!(timings(&u)["run"]["prompt_tokens"], 3);
        assert_eq!(timings(&u)["run"]["rounds"], 1);
    }

    #[test]
    fn usage_details() {
        let u = usage(&usage_of(100, 0, 20));
        assert_eq!(u["completion_tokens_details"]["reasoning_tokens"], 7);
        assert!(u.get("prompt_tokens_details").is_none());
        assert_eq!(u["prompt_tokens"], 100);

        let u = usage(&usage_of(100, 64, 20));
        assert_eq!(u["prompt_tokens_details"]["cached_tokens"], 64);
    }

    #[test]
    fn timings_in_llama_server_shape() {
        let t = timings(&usage_of(100, 60, 20));
        assert_eq!(
            t,
            json!({
                "prompt_n": 40,
                "predicted_n": 20,
                "prompt_ms": 500.0,
                "predicted_ms": 2000.0,
                "prompt_per_second": 80.0,
                "predicted_per_second": 10.0,
                "cache_n": 60,
            })
        );
        let drafted = Usage {
            draft_tokens: 30,
            draft_accepted: 21,
            ..usage_of(10, 0, 5)
        };
        let t = timings(&drafted);
        assert_eq!(t["draft_n"], 30);
        assert_eq!(t["draft_n_accepted"], 21);
        let idle = timings(&Usage::default());
        assert_eq!(idle["prompt_per_second"], 0.0);
        assert_eq!(idle["predicted_per_second"], 0.0);
        assert!(idle.get("loop").is_none());

        let looped = Usage {
            loop_telemetry: Some(hanzo_engine::recurrence::LoopTelemetry {
                loop_mode: Some("adaptive".to_string()),
                passes_requested: 3,
                auto: true,
                passes_selected: 2,
                passes_executed: 2,
                avg_passes: Some(1.6),
                max_passes_executed: Some(3),
                early_exit_rate: Some(0.8),
                halted_early: true,
                exit_reason: Some("adaptive_converged".to_string()),
                halt_threshold: Some(0.08),
                halt_delta_rms: Some(0.042),
                trained_passes: Some(3),
                steps: 5,
                laps: vec![
                    hanzo_engine::recurrence::LapStat {
                        pass: 0,
                        delta_rms: None,
                        cosine_sim: None,
                        duration_ms: 12.5,
                    },
                    hanzo_engine::recurrence::LapStat {
                        pass: 1,
                        delta_rms: Some(0.042),
                        cosine_sim: Some(0.999),
                        duration_ms: 11.8,
                    },
                ],
                ..Default::default()
            }),
            ..usage_of(10, 0, 5)
        };
        let t_loop = timings(&looped);
        assert_eq!(t_loop["loop"]["loop_mode"], "adaptive");
        assert_eq!(t_loop["loop"]["passes_requested"], 3);
        assert_eq!(t_loop["loop"]["passes_selected"], 2);
        assert_eq!(t_loop["loop"]["passes_executed"], 2);
        assert_eq!(t_loop["loop"]["max_passes_executed"], 3);
        assert_eq!(t_loop["loop"]["exit_reason"], "adaptive_converged");
        assert!((t_loop["loop"]["avg_passes"].as_f64().unwrap() - 1.6).abs() < 1e-4);
        assert!((t_loop["loop"]["early_exit_rate"].as_f64().unwrap() - 0.8).abs() < 1e-4);
        assert_eq!(t_loop["loop"]["halted_early"], true);
        assert_eq!(t_loop["loop"]["trained_passes"], 3);
        assert_eq!(t_loop["loop"]["laps"].as_array().unwrap().len(), 2);
    }

    fn call(index: usize, name: &str) -> ToolCallResponse {
        ToolCallResponse {
            index,
            id: format!("call-{name}"),
            tp: ToolCallType::Function,
            function: CalledFunction {
                name: name.to_string(),
                arguments: "{}".to_string(),
            },
        }
    }

    fn chat_chunk(
        calls: Option<Vec<ToolCallResponse>>,
        finish: Option<&str>,
        u: Option<Usage>,
    ) -> ChatCompletionChunkResponse {
        ChatCompletionChunkResponse {
            id: "1".to_string(),
            choices: vec![ChunkChoice {
                finish_reason: finish.map(str::to_string),
                index: 0,
                delta: Delta {
                    content: None,
                    role: "assistant".to_string(),
                    tool_calls: calls,
                    reasoning_content: None,
                },
                logprobs: None,
            }],
            created: 1,
            model: "engine-id".to_string(),
            system_fingerprint: "local".to_string(),
            object: "chat.completion.chunk".to_string(),
            usage: u,
            session_id: None,
        }
    }

    #[test]
    fn response_model_uses_the_registered_pipeline_id() {
        use hanzo_engine::CompletionResponse;

        let resolve = |name: &str| (name == "/weights/local").then(|| "served".to_owned());
        for (pipeline, expected) in [("/weights/local", "served"), ("different", "different")] {
            let chat = ChatCompletionResponse {
                id: "1".into(),
                choices: vec![],
                created: 1,
                model: pipeline.into(),
                system_fingerprint: "local".into(),
                object: "chat.completion".into(),
                usage: usage_of(10, 0, 3),
                agentic_tool_calls: None,
                files: None,
                session_id: None,
            };
            let Response::Done(mut done) = registered(Response::Done(chat), resolve) else {
                panic!("unexpected response")
            };
            let identity = served_identity(&hanzo_engine::ServedDigests {
                checkpoint_sha256: "ab".repeat(32),
                adapter_sha256: None,
                binary_sha256: Some("cd".repeat(32)),
            });
            let framing = Framing {
                served: Some(identity.clone()),
                include_usage: true,
                ..Framing::default()
            };
            framing.finish(&mut done);
            let json = framing.body(&done, &done.usage);
            assert_eq!(json["model"], expected);
            assert_eq!(json["served_identity"], identity);
            let explicit = Framing {
                model: Some("public".to_owned()),
                ..Framing::default()
            };
            explicit.finish(&mut done);
            assert_eq!(done.model, "public");

            let response = CompletionResponse {
                id: "1".into(),
                choices: vec![],
                created: 1,
                model: pipeline.into(),
                system_fingerprint: "local".into(),
                object: "text_completion".into(),
                usage: usage_of(10, 0, 3),
            };
            let Response::CompletionDone(done) =
                registered(Response::CompletionDone(response), resolve)
            else {
                panic!("unexpected response")
            };
            assert_eq!(body(&done, &done.usage)["model"], expected);

            let mut last = chat_chunk(None, Some("stop"), Some(usage_of(10, 0, 3)));
            last.model = pipeline.into();
            let Response::Chunk(last) = registered(Response::Chunk(last), resolve) else {
                panic!("unexpected response")
            };
            let (frame, tail) = chunk(&last, last.usage.as_ref(), &framing);
            let tail = tail.unwrap();
            assert_eq!(frame["model"], expected);
            assert_eq!(tail["model"], expected);
            assert_eq!(tail["served_identity"], identity);
        }
    }

    #[test]
    fn stream_without_include_usage_carries_no_usage() {
        let framing = Framing::default();
        let plain = chat_chunk(None, None, None);
        let (frame, tail) = chunk(&plain, plain.usage.as_ref(), &framing);
        assert!(frame.get("usage").is_none());
        assert!(frame.get("timings").is_none());
        assert!(tail.is_none());

        let last = chat_chunk(None, Some("stop"), Some(usage_of(10, 0, 3)));
        let (frame, tail) = chunk(&last, last.usage.as_ref(), &framing);
        assert!(frame.get("usage").is_none());
        assert_eq!(frame["timings"]["predicted_n"], 3);
        assert!(tail.is_none());
    }

    #[test]
    fn include_usage_adds_a_usage_chunk() {
        let framing = Framing {
            model: Some("served".to_string()),
            include_usage: true,
            single_call: false,
            structured: false,
            structured_schema: None,
            memory_metering: None,
            served: None,
        };
        let plain = chat_chunk(None, None, None);
        let (frame, tail) = chunk(&plain, None, &framing);
        assert!(frame["usage"].is_null());
        assert!(frame.as_object().unwrap().contains_key("usage"));
        assert_eq!(frame["model"], "served");
        assert!(tail.is_none());

        let last = chat_chunk(None, Some("stop"), Some(usage_of(10, 0, 3)));
        let (frame, tail) = chunk(&last, last.usage.as_ref(), &framing);
        assert!(frame["usage"].is_null());
        assert_eq!(frame["timings"]["predicted_n"], 3);
        let tail = tail.expect("a usage chunk");
        assert_eq!(tail["choices"], json!([]));
        assert_eq!(tail["usage"]["completion_tokens"], 3);
        assert_eq!(
            tail["usage"]["completion_tokens_details"]["reasoning_tokens"],
            7
        );
        assert_eq!(tail["timings"]["predicted_n"], 3);
        assert_eq!(tail["model"], "served");
        assert_eq!(tail["object"], "chat.completion.chunk");
        assert_eq!(tail["id"], "1");
    }

    fn digests(adapter: bool, binary: bool) -> hanzo_engine::ServedDigests {
        hanzo_engine::ServedDigests {
            checkpoint_sha256: "ab".repeat(32),
            adapter_sha256: adapter.then(|| "cd".repeat(32)),
            binary_sha256: binary.then(|| "ef".repeat(32)),
        }
    }

    #[test]
    fn the_engine_states_the_digests_the_identity_has_and_no_others() {
        let (ab, cd, ef) = ("ab".repeat(32), "cd".repeat(32), "ef".repeat(32));
        for (adapter, binary, want) in [
            (
                false,
                false,
                format!(r#"{{"engine":{{"checkpoint_sha256":"{ab}"}}}}"#),
            ),
            (
                false,
                true,
                format!(r#"{{"engine":{{"checkpoint_sha256":"{ab}","binary_sha256":"{ef}"}}}}"#),
            ),
            (
                true,
                true,
                format!(
                    r#"{{"engine":{{"checkpoint_sha256":"{ab}","adapter_sha256":"{cd}","binary_sha256":"{ef}"}}}}"#
                ),
            ),
        ] {
            assert_eq!(served_identity(&digests(adapter, binary)).to_string(), want);
        }
    }

    #[test]
    fn the_response_that_ends_the_request_states_who_served_it() {
        let served = served_identity(&digests(false, true));
        let framing = Framing {
            served: Some(served.clone()),
            ..Framing::default()
        };
        let finished = usage_of(10, 0, 3);
        assert_eq!(
            framing.body(&json!({"id": "1"}), &finished)["served_identity"],
            served
        );

        // A stream states it on the chunk that carries the usage, and on no other.
        let plain = chat_chunk(None, None, None);
        let (frame, tail) = chunk(&plain, None, &framing);
        assert!(frame.get("served_identity").is_none());
        assert!(tail.is_none());
        let last = chat_chunk(None, Some("stop"), Some(finished.clone()));
        let (frame, tail) = chunk(&last, last.usage.as_ref(), &framing);
        assert_eq!(frame["served_identity"], served);
        assert!(tail.is_none());

        // With `include_usage` the usage chunk after it states it too.
        let framing = Framing {
            include_usage: true,
            ..framing
        };
        let (frame, tail) = chunk(&last, last.usage.as_ref(), &framing);
        assert_eq!(frame["served_identity"], served);
        assert_eq!(tail.expect("a usage chunk")["served_identity"], served);
    }

    #[test]
    fn a_response_nobody_measured_has_no_served_identity_key() {
        let framing = Framing {
            include_usage: true,
            ..Framing::default()
        };
        let finished = usage_of(10, 0, 3);
        assert!(framing
            .body(&json!({"id": "1"}), &finished)
            .get("served_identity")
            .is_none());
        let last = chat_chunk(None, Some("stop"), Some(finished));
        let (frame, tail) = chunk(&last, last.usage.as_ref(), &framing);
        assert!(frame.get("served_identity").is_none());
        assert!(tail
            .expect("a usage chunk")
            .get("served_identity")
            .is_none());
    }

    #[test]
    fn first_call_only_when_parallel_calls_are_off() {
        let mut off = FirstCall::new(true);
        let mut both = chat_chunk(Some(vec![call(0, "a"), call(1, "b")]), None, None);
        off.chunk(&mut both);
        let calls = both.choices[0].delta.tool_calls.as_ref().unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "a");
        let mut later = chat_chunk(Some(vec![call(0, "c")]), Some("tool_calls"), None);
        off.chunk(&mut later);
        assert!(later.choices[0].delta.tool_calls.is_none());

        let mut on = FirstCall::new(false);
        let mut both = chat_chunk(Some(vec![call(0, "a"), call(1, "b")]), None, None);
        on.chunk(&mut both);
        assert_eq!(both.choices[0].delta.tool_calls.as_ref().unwrap().len(), 2);
    }
    /// One answer as a finished body and as a stream, so the two are judged on the same text.
    fn answered(
        content: Option<&str>,
        reasoning: Option<&str>,
        calls: Option<Vec<ToolCallResponse>>,
        finish: &str,
    ) -> (Option<String>, Option<String>) {
        let framing = Framing {
            structured: true,
            ..Framing::default()
        };
        let body = hanzo_engine::ChatCompletionResponse {
            id: "1".into(),
            choices: vec![hanzo_engine::Choice {
                finish_reason: finish.into(),
                index: 0,
                message: hanzo_engine::ResponseMessage {
                    content: content.map(str::to_string),
                    role: "assistant".into(),
                    tool_calls: calls.clone(),
                    reasoning_content: reasoning.map(str::to_string),
                },
                logprobs: None,
            }],
            created: 1,
            model: "m".into(),
            system_fingerprint: "local".into(),
            object: "chat.completion".into(),
            usage: Usage::default(),
            agentic_tool_calls: None,
            files: None,
            session_id: None,
        };
        let mut stream = Structured::new(true);
        let mut verdict = None;
        // The answer arrives in two halves, the finish on the last.
        let (a, b) = content.map_or((None, None), |c| {
            let at = c.len() / 2;
            (Some(c[..at].to_string()), Some(c[at..].to_string()))
        });
        for (part, finish) in [(a, None), (b, Some(finish))] {
            let mut c = chat_chunk(calls.clone(), finish, None);
            c.choices[0].delta.content = part;
            c.choices[0].delta.reasoning_content = reasoning.map(str::to_string);
            verdict = stream.chunk(&c).or(verdict);
        }
        (framing.unstructured(&body), verdict)
    }

    #[test]
    fn structured_output_is_json_in_content_or_an_explicit_error_in_stream_and_body_alike() {
        let json = Some(r#"{"name":"Alice","age":30}"#);
        // Valid JSON in content passes, with or without the reasoning that preceded it.
        for reasoning in [None, Some("the schema wants name and age")] {
            let (body, stream) = answered(json, reasoning, None, "stop");
            assert_eq!((body, stream), (None, None));
        }
        // Reasoning is never promoted to the answer: JSON only there is a missing answer.
        let (body, stream) = answered(None, json, None, "stop");
        assert_eq!(body, stream);
        assert!(body.unwrap().contains("only reasoning"));
        // Nothing at all.
        let (body, stream) = answered(None, None, None, "stop");
        assert_eq!(body, stream);
        assert!(body.unwrap().contains("no answer"));
        // Cut off by the token limit: incomplete, even where the prefix is whole JSON.
        let (body, stream) = answered(Some(r#"{"name":"Al"#), None, None, "length");
        assert_eq!(body, stream);
        assert!(body.unwrap().contains("incomplete"));
        let (body, stream) = answered(json, None, None, "length");
        assert_eq!(body, stream);
        assert!(body.unwrap().contains("incomplete"));
        // Not JSON.
        let (body, stream) = answered(Some("Sure! Here you go"), None, None, "stop");
        assert_eq!(body, stream);
        assert!(body.unwrap().contains("not valid JSON"));
        // A tool call answers instead of the JSON.
        let (body, stream) = answered(None, None, Some(vec![call(0, "a")]), "tool_calls");
        assert_eq!((body, stream), (None, None));
        // A request that did not ask for JSON is never judged.
        let mut off = Structured::new(false);
        let mut c = chat_chunk(None, Some("stop"), None);
        c.choices[0].delta.content = Some("hello".into());
        assert_eq!(off.chunk(&c), None);
    }

    #[test]
    fn structured_schema_rejects_schema_violations_in_both_stream_and_body() {
        let schema = json!({
            "type": "object",
            "properties": {
                "symbol": { "type": "string" },
                "price": { "type": "number" },
                "stance": { "type": "string", "enum": ["bull", "bear", "neutral"] }
            },
            "required": ["symbol", "price", "stance"],
            "additionalProperties": false
        });
        let check = |content: &str| {
            let framing = Framing {
                structured: true,
                structured_schema: Some(schema.clone()),
                ..Framing::default()
            };
            let body = hanzo_engine::ChatCompletionResponse {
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
                model: "zen7".into(),
                system_fingerprint: "local".into(),
                object: "chat.completion".into(),
                usage: Usage::default(),
                agentic_tool_calls: None,
                files: None,
                session_id: None,
            };
            let mut stream = Structured::with_schema(true, Some(schema.clone()));
            let mid = content.len() / 2;
            let mut c1 = chat_chunk(None, None, None);
            c1.choices[0].delta.content = Some(content[..mid].to_string());
            let mut c2 = chat_chunk(None, Some("stop"), None);
            c2.choices[0].delta.content = Some(content[mid..].to_string());
            let s_verdict = stream.chunk(&c1).or_else(|| stream.chunk(&c2));
            (framing.unstructured(&body), s_verdict)
        };

        // Conforming JSON passes both body and stream
        let (b, s) = check(r#"{"symbol":"AAPL","price":225.5,"stance":"bull"}"#);
        assert_eq!(b, None);
        assert_eq!(s, None);

        // Syntactically valid JSON violating enum, required, or additionalProperties fails both
        for bad in [
            r#"{"symbol":"AAPL","price":225.5,"stance":"moon"}"#,
            r#"{"symbol":"AAPL","price":225.5}"#,
            r#"{"symbol":"AAPL","price":225.5,"stance":"bull","extra":1}"#,
        ] {
            let (b, s) = check(bad);
            assert!(
                b.as_deref()
                    .is_some_and(|m| m.starts_with(STRUCTURED_FAILED)),
                "body must reject schema violation {bad}, got {b:?}"
            );
            assert_eq!(b, s, "stream and body verdicts must match for {bad}");
        }
    }

    #[test]
    fn timings_surfaces_latent_edit_receipt() {
        let mut u = usage_of(12, 0, 4);
        assert!(timings(&u).get("latent_edit").is_none());
        u.latent_edit = Some(hanzo_engine::latent_edit::LatentEditReceipt {
            edit_id: "steer-v1".into(),
            effective_edit_id: "abc123".into(),
            coordinate_revision: "zen6:L4:D4".into(),
            backend: "cpu".into(),
            applied_steps: 2,
            total_positions_edited: 4,
            total_delta_l2_norm: 1.5,
            max_step_delta_l2_norm: 1.0,
            per_layer: vec![],
            discarded_on_finish: true,
        });
        let t = timings(&u);
        assert_eq!(t["latent_edit"]["edit_id"], "steer-v1");
        assert_eq!(t["latent_edit"]["applied_steps"], 2);
        assert_eq!(t["latent_edit"]["discarded_on_finish"], true);
    }
}
