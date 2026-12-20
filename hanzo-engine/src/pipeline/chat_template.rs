use std::collections::HashMap;
use std::sync::{Arc, LazyLock};

use anyhow::Result;
use either::Either;
use indexmap::IndexMap;
use itertools::Itertools;
use minijinja::{context, value::Kwargs, Environment, Error, ErrorKind, Value};
use parking_lot::Mutex;
use regex::Regex;
use serde::{Deserialize, Serialize};
use tokenizers::Tokenizer;
use tracing::trace;

use crate::{MessageContent, ModelGenerationDefaults, Tool};

const SUPPORTED_ALTERNATE_EOS: &[&str] = &[
    "<|im_end|>",      // Handle ChatML case
    "<end_of_turn>",   // Handle Gemma2 chat case
    "<|end_of_text|>", // Hermes
    "<|end|>",         // Phi-3, Phi-3.5, Harmony
    "<|eot_id|>",      // Llama 3
    "<|message|>",     // Harmony
    "<|start|>",       // Harmony
    "<|channel|>",     // Harmony
];

/// Repository default for templates that support an explicit thinking toggle.
const DEFAULT_ENABLE_THINKING: bool = true;

#[allow(dead_code)]
#[derive(Debug, Deserialize)]
pub struct AddedTokensDecoder {
    __type: Option<String>,
    pub content: String,
    lstrip: bool,
    normalized: bool,
    rstrip: bool,
    single_word: bool,
    special: Option<bool>,
}

fn raise_exception(msg: String) -> Result<String, minijinja::Error> {
    Err(minijinja::Error::new(ErrorKind::InvalidOperation, msg))
}

#[derive(Debug, Deserialize)]
pub struct BeginEndUnkPadTok(
    #[serde(with = "either::serde_untagged")] pub Either<String, AddedTokensDecoder>,
);

#[derive(Debug, Deserialize)]
pub struct ChatTemplateValue(
    #[serde(with = "either::serde_untagged")] pub Either<String, Vec<HashMap<String, String>>>,
);

#[allow(dead_code)]
#[derive(Debug, Deserialize, Default)]
/// Template for chat models including bos/eos/unk as well as the chat template.
pub struct ChatTemplate {
    add_bos_token: Option<bool>,
    add_eos_token: Option<bool>,
    added_tokens_decoder: Option<HashMap<String, AddedTokensDecoder>>,
    additional_special_tokens: Option<Vec<String>>,
    pub bos_token: Option<BeginEndUnkPadTok>,

    /// Jinja format [chat templating] for chat completion.
    ///
    /// [chat templating]: https://huggingface.co/docs/transformers/chat_templating
    pub chat_template: Option<ChatTemplateValue>,
    clean_up_tokenization_spaces: Option<bool>,
    device_map: Option<String>,
    pub eos_token: Option<BeginEndUnkPadTok>,
    legacy: Option<bool>,
    model_max_length: Option<f64>,
    pub pad_token: Option<BeginEndUnkPadTok>,
    sp_model_kwargs: Option<HashMap<String, String>>,
    spaces_between_special_tokens: Option<bool>,
    tokenizer_class: Option<String>,
    truncation_size: Option<String>,
    pub unk_token: Option<BeginEndUnkPadTok>,
    use_default_system_prompt: Option<bool>,
}

impl ChatTemplate {
    pub fn has_chat_template(&self) -> bool {
        self.chat_template.is_some()
    }

    pub(crate) fn get_template_contents(&self) -> Vec<String> {
        match self.chat_template.as_ref() {
            Some(t) => match &t.0 {
                Either::Left(s) => vec![s.clone()],
                Either::Right(vec) => vec.iter().flat_map(|m| m.values().cloned()).collect(),
            },
            None => vec![],
        }
    }

    /// Check if this chat template uses OpenAI Harmony format.
    pub fn is_harmony_format(&self) -> bool {
        self.get_template_contents()
            .iter()
            .any(|t| crate::reasoning_parsers::harmony::is_harmony_template(t))
    }

    /// Check if this chat template uses `<think>...</think>` tags for reasoning.
    ///
    /// This is mutually exclusive with Harmony format - if the template uses
    /// Harmony format, this returns false even if think tags are present.
    pub fn uses_think_tags(&self) -> bool {
        // Don't enable if Harmony format is detected (mutual exclusivity)
        if self.is_harmony_format() {
            return false;
        }

        self.get_template_contents()
            .iter()
            .any(|t| crate::reasoning_parsers::tag_based::is_think_tag_template(t))
    }

    /// Check if the template uses Gemma 4 channel-based reasoning tags.
    pub fn uses_channel_tags(&self) -> bool {
        self.get_template_contents()
            .iter()
            .any(|t| crate::reasoning_parsers::tag_based::is_channel_tag_template(t))
    }

    /// Whether the template asks for tool calls as Qwen XML
    /// (`<tool_call><function=NAME><parameter=KEY>VALUE</parameter></function></tool_call>`)
    /// rather than a JSON body.
    pub fn uses_xml_tool_calls(&self) -> bool {
        self.get_template_contents()
            .iter()
            .any(|t| t.contains("<function=") && t.contains("<parameter="))
    }

    /// The `reasoning_effort` this template renders when a request sets none, as
    /// [`template_effort`] leaves it: `high` for Zen 7 templates naming both `xhigh` and `high`,
    /// `xhigh` for templates naming `xhigh` without `high` (Qwen3.8), and `medium` elsewhere.
    pub fn default_reasoning_effort(&self) -> &'static str {
        let contents = self.get_template_contents();
        if contents.iter().any(|t| t.contains("xhigh")) {
            if contents
                .iter()
                .any(|t| t.contains("'high'") || t.contains("\"high\""))
            {
                "high"
            } else {
                "xhigh"
            }
        } else {
            "medium"
        }
    }

    pub fn eos_tok(&self) -> Option<String> {
        match self.eos_token.as_ref()?.0 {
            Either::Left(ref lit) => Some(lit.clone()),
            Either::Right(ref added) => Some(added.content.clone()),
        }
    }

    pub fn bos_tok(&self) -> Option<String> {
        match self.bos_token.as_ref()?.0 {
            Either::Left(ref lit) => Some(lit.clone()),
            Either::Right(ref added) => Some(added.content.clone()),
        }
    }

    pub fn unk_tok(&self) -> Option<String> {
        match self.unk_token.as_ref()?.0 {
            Either::Left(ref lit) => Some(lit.clone()),
            Either::Right(ref added) => Some(added.content.clone()),
        }
    }
}

pub fn calculate_eos_tokens(
    chat_template: &ChatTemplate,
    gen_conf: Option<&GenerationConfig>,
    tokenizer: &Tokenizer,
) -> Vec<u32> {
    let mut eos_tok_ids = chat_template.eos_tok().map(|x| vec![x]).unwrap_or_default();
    let mut bos_tok_ids = chat_template.bos_tok().map(|b| vec![b]).unwrap_or_default();

    let templates = chat_template.get_template_contents();

    for alternate in SUPPORTED_ALTERNATE_EOS {
        if tokenizer.get_vocab(true).contains_key(*alternate)
            && templates.iter().any(|t| t.contains(*alternate))
        {
            eos_tok_ids.push(alternate.to_string())
        }
    }

    if let Some(gen_conf) = gen_conf {
        if let Some(eos_field) = gen_conf.eos_token_id.as_ref() {
            let ids = match eos_field {
                Either::Left(id) => vec![*id],
                Either::Right(ids) => ids.clone(),
            };
            for id in ids {
                let s = tokenizer
                    .decode(&[id], false)
                    .unwrap_or_else(|_| panic!("Unable to decode id {id})"));
                if !eos_tok_ids.contains(&s) {
                    eos_tok_ids.push(s);
                }
            }
        }

        if let Some(bos_field) = gen_conf.bos_token_id.as_ref() {
            let ids = match bos_field {
                Either::Left(id) => vec![*id],
                Either::Right(ids) => ids.clone(),
            };
            for id in ids {
                let s = tokenizer
                    .decode(&[id], false)
                    .unwrap_or_else(|_| panic!("Unable to decode id {id})"));
                if !bos_tok_ids.contains(&s) {
                    bos_tok_ids.push(s);
                }
            }
        }
    }

    eos_tok_ids = eos_tok_ids.into_iter().dedup().collect::<Vec<_>>();
    bos_tok_ids = bos_tok_ids.into_iter().dedup().collect::<Vec<_>>();

    let bos_render = bos_tok_ids
        .iter()
        .map(|val| format!("{val:?}"))
        .collect::<Vec<String>>()
        .join(", ");
    let eos_render = eos_tok_ids
        .iter()
        .map(|val| format!("{val:?}"))
        .collect::<Vec<String>>()
        .join(", ");

    trace!(
        "bos_toks = {bos_render}, eos_toks = {eos_render}, unk_tok = {}",
        chat_template.unk_tok().unwrap_or("`None`".to_string()),
    );

    let mut eos_toks = Vec::new();
    for eos_tok in eos_tok_ids {
        // dbc-validation: skip unresolved EOS instead of panicking. Some Qwen3.6
        // MoE GGUFs carry a chat-template EOS string that is not present in the
        // tokenizer vocab (decodes to garbage e.g. the bytes "หนัง"); the upstream
        // code panics here, blocking the model from loading at all. Skip-with-warn
        // so the MoE compute path can be exercised.
        match tokenizer.get_vocab(true).get(&eos_tok).copied() {
            Some(id) => eos_toks.push(id),
            None => tracing::warn!("[dbc-validation] skipping unresolved EOS token `{eos_tok}`"),
        }
    }
    eos_toks
}

#[allow(dead_code)]
#[derive(Debug, Clone, Deserialize)]
pub struct GenerationConfig {
    #[serde(default)]
    #[serde(with = "either::serde_untagged_optional")]
    bos_token_id: Option<Either<u32, Vec<u32>>>,
    #[serde(default)]
    #[serde(with = "either::serde_untagged_optional")]
    eos_token_id: Option<Either<u32, Vec<u32>>>,
    #[serde(default)]
    do_sample: Option<bool>,
    #[serde(default)]
    temperature: Option<f64>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    top_p: Option<f64>,
    #[serde(default)]
    min_p: Option<f64>,
    #[serde(default)]
    repetition_penalty: Option<f32>,
    #[serde(default)]
    max_new_tokens: Option<usize>,
    #[serde(default)]
    max_length: Option<usize>,
}

impl GenerationConfig {
    pub fn generation_defaults(&self) -> Option<ModelGenerationDefaults> {
        let defaults = ModelGenerationDefaults {
            do_sample: self.do_sample,
            temperature: self.temperature,
            top_k: self.top_k,
            top_p: self.top_p,
            min_p: self.min_p,
            repetition_penalty: self.repetition_penalty,
            max_new_tokens: self.max_new_tokens,
            max_length: self.max_length,
        };

        if defaults.is_empty() {
            None
        } else {
            Some(defaults)
        }
    }
}

fn tojson(value: Value, kwargs: Kwargs) -> Result<Value, Error> {
    if let Ok(indent) = kwargs.get::<usize>("indent") {
        // Cap the indent: it feeds `b" ".repeat(indent)`, so an attacker-controlled template could request a huge allocation or capacity-overflow panic.
        const MAX_INDENT: usize = 256;
        if indent > MAX_INDENT {
            return Err(Error::new(
                ErrorKind::InvalidOperation,
                format!("tojson `indent` of {indent} exceeds the maximum of {MAX_INDENT}"),
            ));
        }
        let mut buf = Vec::new();
        let repeat = b" ".repeat(indent);
        let formatter = serde_json::ser::PrettyFormatter::with_indent(&repeat);
        let mut ser = serde_json::Serializer::with_formatter(&mut buf, formatter);
        value.serialize(&mut ser).map_err(|err| {
            Error::new(ErrorKind::BadSerialization, "cannot serialize to JSON").with_source(err)
        })?;
        String::from_utf8(buf).map_err(|err| {
            Error::new(ErrorKind::BadSerialization, "cannot serialize to JSON").with_source(err)
        })
    } else {
        serde_json::to_string(&value).map_err(|err| {
            Error::new(ErrorKind::BadSerialization, "cannot serialize to JSON").with_source(err)
        })
    }
    .map_err(|err| {
        Error::new(ErrorKind::InvalidOperation, "cannot serialize to JSON").with_source(err)
    })
    .map(|s| {
        // When this filter is used the return value is safe for both HTML and JSON
        let mut rv = String::with_capacity(s.len());
        for c in s.chars() {
            match c {
                '<' => rv.push_str("\\u003c"),
                '>' => rv.push_str("\\u003e"),
                '&' => rv.push_str("\\u0026"),
                '\'' => rv.push_str("\\u0027"),
                _ => rv.push(c),
            }
        }
        Value::from_safe_string(rv)
    })
}

fn fromjson(value: Value) -> Result<Value, Error> {
    if let Some(s) = value.as_str() {
        let trimmed = s.trim();
        if trimmed.is_empty() {
            return Ok(Value::from(
                std::collections::BTreeMap::<String, Value>::new(),
            ));
        }
        serde_json::from_str::<serde_json::Value>(trimmed)
            .map(Value::from_serialize)
            .map_err(|err| {
                Error::new(ErrorKind::InvalidOperation, "cannot parse JSON").with_source(err)
            })
    } else {
        Ok(value)
    }
}

fn strftime_now(fmt: String) -> Result<String, minijinja::Error> {
    let date = chrono::Utc::now();
    let date_string = date.format(&fmt).to_string();
    Ok(date_string)
}

use crate::request::ReasoningEffort;

/// Check if a chat template uses Gemma 4 tool call tokens.
fn is_gemma4_tool_template(template: &str) -> bool {
    template.contains("<|tool_call>") && template.contains("<tool_call|>")
}

/// Check if a chat template expects `tool_calls[].function.arguments` as a mapping/dict
/// rather than a raw JSON string (e.g. Qwen3.5/Zen 7 `arguments | items` / `arguments is mapping`,
/// Gemma 4 `<|"|>`).
fn expects_dict_tool_arguments(template: &str) -> bool {
    is_gemma4_tool_template(template)
        || template.contains("arguments|items")
        || template.contains("arguments | items")
        || template.contains("arguments.items()")
        || template.contains("arguments is mapping")
        || template.contains("Expected dict")
        || (template.contains("<function=") && template.contains("<parameter="))
}

/// Parse tool_call `arguments` fields from JSON strings into objects.
///
/// The OpenAI API returns `tool_calls[i].function.arguments` as a JSON string,
/// but Zen 7 (`arguments is mapping` / `arguments | items` / `arguments.items()`, raising on non-dict)
/// and Gemma 4 (`format_argument`) expect a mapping (object).
fn parse_tool_call_arguments(messages: &mut [IndexMap<String, MessageContent>], strict_dict: bool) {
    let parse_arg_value = |val: &mut serde_json::Value| match val {
        serde_json::Value::String(json_str) => {
            let trimmed = json_str.trim();
            if trimmed.is_empty() {
                *val = serde_json::Value::Object(serde_json::Map::new());
            } else if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(trimmed) {
                if parsed.is_object() {
                    *val = parsed;
                } else if strict_dict {
                    let mut m = serde_json::Map::new();
                    m.insert("_raw".to_string(), parsed);
                    *val = serde_json::Value::Object(m);
                }
            } else if strict_dict {
                let mut m = serde_json::Map::new();
                m.insert(
                    "_raw".to_string(),
                    serde_json::Value::String(json_str.clone()),
                );
                *val = serde_json::Value::Object(m);
            }
        }
        serde_json::Value::Null if strict_dict => {
            *val = serde_json::Value::Object(serde_json::Map::new());
        }
        serde_json::Value::Object(_) => {}
        other if strict_dict => {
            let taken = std::mem::replace(other, serde_json::Value::Null);
            let mut m = serde_json::Map::new();
            m.insert("_raw".to_string(), taken);
            *other = serde_json::Value::Object(m);
        }
        _ => {}
    };

    for message in messages.iter_mut() {
        let is_assistant = message
            .get("role")
            .and_then(|v| match v {
                Either::Left(s) => Some(s.as_str()),
                _ => None,
            })
            .is_some_and(|r| r == "assistant");
        if !is_assistant {
            continue;
        }

        let Some(Either::Right(tool_calls)) = message.get_mut("tool_calls") else {
            continue;
        };
        for tc in tool_calls.iter_mut() {
            // tool_calls[i].function.arguments
            if let Some(serde_json::Value::Object(func)) = tc.get_mut("function") {
                if let Some(arg_val) = func.get_mut("arguments") {
                    parse_arg_value(arg_val);
                }
            } else if let Some(arg_val) = tc.get_mut("arguments") {
                // Flat tool_calls[i].arguments fallback
                parse_arg_value(arg_val);
            }
        }
    }
}

#[cfg(test)]
fn parse_gemma4_tool_call_arguments(messages: &mut [IndexMap<String, MessageContent>]) {
    parse_tool_call_arguments(messages, false);
}

/// Strip Jinja2 `{% generation %}` / `{% endgeneration %}` assistant-mask tags
/// (which `minijinja` does not support) while preserving any `-`/`~` whitespace
/// control markers on either side of the tag.
fn strip_generation_tags(template: &str) -> String {
    static RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    let re = RE.get_or_init(|| {
        Regex::new(r"\{%(?P<left>[-~])?\s*(?:end)?generation\s*(?P<right>[-~])?%\}").unwrap()
    });
    re.replace_all(template, |caps: &regex::Captures| {
        let left = caps.name("left").map(|m| m.as_str());
        let right = caps.name("right").map(|m| m.as_str());
        match (left, right) {
            (Some(l), Some(r)) => format!("{{{{{l} \"\" {r}}}}}"),
            (Some(l), None) => format!("{{{{{l} \"\" }}}}"),
            (None, Some(r)) => format!("{{{{ \"\" {r}}}}}"),
            (None, None) => String::new(),
        }
    })
    .into_owned()
}

/// Pre-process messages for Gemma 4 tool templates.
///
/// The Gemma 4 chat template expects `tool_responses` as a field on a
/// **user** message, but the OpenAI API sends `role: "tool"` as separate
/// messages. This function replaces consecutive `role: "tool"` messages
/// with a single `role: "user"` message carrying the `tool_responses`
/// field, matching the format HF transformers builds for this template.
///
/// Additionally, when the preceding assistant message has structured
/// `tool_calls`, its raw-JSON `content` is cleared so the template only
/// renders the `<|tool_call>` tags.
fn preprocess_gemma4_tool_messages(messages: &mut Vec<IndexMap<String, MessageContent>>) {
    let mut result: Vec<IndexMap<String, MessageContent>> = Vec::with_capacity(messages.len());
    let mut i = 0;

    while i < messages.len() {
        let is_tool = messages[i]
            .get("role")
            .and_then(|v| match v {
                Either::Left(s) => Some(s.as_str()),
                _ => None,
            })
            .is_some_and(|r| r == "tool");

        if !is_tool {
            let mut msg = std::mem::take(&mut messages[i]);

            // When an assistant message has structured tool_calls, clear the
            // raw-JSON content so the template only renders <|tool_call> tags.
            let is_assistant = msg
                .get("role")
                .and_then(|v| match v {
                    Either::Left(s) => Some(s.as_str()),
                    _ => None,
                })
                .is_some_and(|r| r == "assistant");
            if is_assistant && (msg.contains_key("tool_calls") || !msg.contains_key("content")) {
                msg.insert("content".to_string(), Either::Left(String::new()));
            }

            result.push(msg);
            i += 1;
            continue;
        }

        // Collect consecutive tool messages into a single tool_responses list.
        let mut tool_responses: Vec<IndexMap<String, serde_json::Value>> = Vec::new();
        let mut media_parts: Vec<IndexMap<String, serde_json::Value>> = Vec::new();
        while i < messages.len() {
            let is_tool = messages[i]
                .get("role")
                .and_then(|v| match v {
                    Either::Left(s) => Some(s.as_str()),
                    _ => None,
                })
                .is_some_and(|r| r == "tool");
            if !is_tool {
                break;
            }

            let tool_msg = &messages[i];

            let name = tool_msg
                .get("name")
                .and_then(|v| match v {
                    Either::Left(s) => Some(s.clone()),
                    _ => None,
                })
                .unwrap_or_else(|| "unknown".to_string());

            let content = match tool_msg.get("content") {
                Some(Either::Left(s)) => s.clone(),
                Some(Either::Right(parts)) => {
                    let mut text = String::new();
                    for part in parts {
                        match part.get("type").and_then(|v| v.as_str()) {
                            Some("text") => {
                                if let Some(t) = part.get("text").and_then(|v| v.as_str()) {
                                    text.push_str(t);
                                }
                            }
                            Some("image") | Some("audio") | Some("video") => {
                                media_parts.push(part.clone());
                            }
                            _ => {}
                        }
                    }
                    text
                }
                _ => String::new(),
            };

            let response_value: serde_json::Value =
                serde_json::from_str(&content).unwrap_or(serde_json::Value::String(content));

            let mut entry = IndexMap::new();
            entry.insert("name".to_string(), serde_json::Value::String(name));
            entry.insert("response".to_string(), response_value);
            tool_responses.push(entry);

            i += 1;
        }

        // Create a user message with the collected tool_responses.
        let mut user_msg: IndexMap<String, MessageContent> = IndexMap::new();
        user_msg.insert("role".to_string(), Either::Left("user".to_string()));
        user_msg.insert("tool_responses".to_string(), Either::Right(tool_responses));
        if !media_parts.is_empty() {
            user_msg.insert("content".to_string(), Either::Right(media_parts));
        }
        result.push(user_msg);
    }

    *messages = result;
}

/// The `reasoning_effort` a template receives, chosen here and nowhere else.
/// - Templates with both `xhigh` and `high` (Zen 7): `high` stays `high`, `xhigh` stays `xhigh`,
///   and `medium` maps to `high` if the template does not accept `'medium'`.
/// - Templates with `xhigh` but no `high` (Qwen3.8: `xhigh|medium|low`): `high` and `xhigh` both
///   map to `xhigh` so Qwen3.8 never raises on `high`.
/// - Templates without `xhigh` (gpt-oss harmony): `high` and `xhigh` both map to `high`.
/// Unset is left undefined where the template names `xhigh` so its own default applies; elsewhere
/// it stays `medium`.
fn template_effort(effort: Option<ReasoningEffort>, template: &str) -> Option<&'static str> {
    let xhigh = template.contains("xhigh");
    let has_high = template.contains("'high'") || template.contains("\"high\"");
    // Zen 7 accepts ('xhigh', 'high', 'low', 'off') and raises on 'medium' when older snapshots
    // lack the medium->high alias.
    let zen7_no_medium = xhigh && !template.contains("'medium'") && has_high;
    match effort {
        Some(ReasoningEffort::Low) => Some("low"),
        Some(ReasoningEffort::Medium) if zen7_no_medium => Some("high"),
        Some(ReasoningEffort::Medium) => Some("medium"),
        Some(ReasoningEffort::High) if xhigh && !has_high => Some("xhigh"),
        Some(ReasoningEffort::High) => Some("high"),
        Some(ReasoningEffort::XHigh) if xhigh => Some("xhigh"),
        Some(ReasoningEffort::XHigh) => Some("high"),
        None if xhigh => None,
        None => Some("medium"),
    }
}

/// A template variable that is undefined when unset, so `is defined` sees the difference.
fn defined<T: Into<Value>>(value: Option<T>) -> Value {
    value.map(Into::into).unwrap_or(Value::UNDEFINED)
}

/// Normalize OpenAI Responses `developer` role and multi-`system` sequences for
/// Jinja templates that do not handle `developer` or non-initial `system` messages.
fn normalize_developer_and_system_messages(
    messages: &mut Vec<IndexMap<String, MessageContent>>,
    template: &str,
) {
    let extract_text = |content: Option<&MessageContent>| -> String {
        match content {
            Some(Either::Left(s)) => s.clone(),
            Some(Either::Right(parts)) => parts
                .iter()
                .filter_map(|p| p.get("text").and_then(|v| v.as_str()))
                .collect::<Vec<_>>()
                .join(""),
            None => String::new(),
        }
    };
    fn role_of(msg: &IndexMap<String, MessageContent>) -> Option<&str> {
        match msg.get("role") {
            Some(Either::Left(s)) => Some(s.as_str()),
            _ => None,
        }
    }

    let has_developer = messages.iter().any(|m| role_of(m) == Some("developer"));
    if !template.contains("developer") && has_developer {
        for msg in messages.iter_mut() {
            if role_of(msg) == Some("developer") {
                msg.insert("role".to_string(), Either::Left("system".to_string()));
            }
        }
    }

    let system_count = messages
        .iter()
        .filter(|m| role_of(m) == Some("system"))
        .count();
    let non_first_system = system_count > 0 && role_of(&messages[0]) != Some("system");
    if system_count <= 1
        && (!non_first_system || !template.contains("System message must be at the beginning"))
    {
        return;
    }

    let strict_system_first = template.contains("System message must be at the beginning")
        || !template.contains("developer");
    if !strict_system_first || messages.is_empty() {
        return;
    }

    let mut out: Vec<IndexMap<String, MessageContent>> = Vec::with_capacity(messages.len());
    let mut leading_system_parts: Vec<String> = Vec::new();
    let mut in_leading_system = true;

    for mut msg in messages.drain(..) {
        if role_of(&msg) == Some("system") {
            let text = extract_text(msg.get("content"));
            if in_leading_system {
                if !text.trim().is_empty() {
                    leading_system_parts.push(text);
                }
            } else if template.contains("System message must be at the beginning") {
                msg.insert("role".to_string(), Either::Left("user".to_string()));
                msg.insert("content".to_string(), Either::Left(text));
                out.push(msg);
            } else {
                out.push(msg);
            }
        } else {
            if in_leading_system {
                in_leading_system = false;
                if !leading_system_parts.is_empty() {
                    let mut sys_msg = IndexMap::new();
                    sys_msg.insert("role".to_string(), Either::Left("system".to_string()));
                    sys_msg.insert(
                        "content".to_string(),
                        Either::Left(leading_system_parts.join("\n\n")),
                    );
                    out.push(sys_msg);
                }
            }
            out.push(msg);
        }
    }

    if in_leading_system && !leading_system_parts.is_empty() {
        let mut sys_msg = IndexMap::new();
        sys_msg.insert("role".to_string(), Either::Left("system".to_string()));
        sys_msg.insert(
            "content".to_string(),
            Either::Left(leading_system_parts.join("\n\n")),
        );
        out.push(sys_msg);
    }

    *messages = out;
}

static DESC_RANGE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"range\((?P<expr>[^,]+),\s*-1,\s*-1\)").unwrap());

const CHAT_TEMPLATE_ENV_CACHE_CAP: usize = 64;

static CHAT_TEMPLATE_ENV_CACHE: LazyLock<Mutex<IndexMap<String, Arc<Environment<'static>>>>> =
    LazyLock::new(|| Mutex::new(IndexMap::with_capacity(16)));

fn get_or_compile_chat_env(resolved_template: &str) -> Result<Arc<Environment<'static>>> {
    {
        let cache = CHAT_TEMPLATE_ENV_CACHE.lock();
        if let Some(env) = cache.get(resolved_template) {
            return Ok(Arc::clone(env));
        }
    }

    let mut template = resolved_template.replace("[::-1]", "|reverse");
    // Convert Python-style descending ranges `range(..., -1, -1)` to a forward
    // range followed by Jinja's `|reverse` filter so it works even when
    // negative-step ranges aren't supported.
    template = DESC_RANGE_RE
        .replace_all(&template, |caps: &regex::Captures| {
            format!("range({})|reverse", &caps["expr"])
        })
        .into_owned();

    if template.contains("{{ meta }}") {
        // Fix for GLM4 models
        template = template.replace("{%- set meta = message.get(\"metadata\", \"\") %}", "");
        template = template.replace("{{ meta }}", "");
    }
    template = strip_generation_tags(&template);

    let mut env = Environment::new();
    // enable python methods such as .strip()
    env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
    // https://github.com/huggingface/transformers/blob/76a33a10923ccc1074917f6b6a1e719e626b7dc9/src/transformers/tokenization_utils_base.py#L1842
    env.set_lstrip_blocks(true);
    env.set_trim_blocks(true);
    env.add_function("raise_exception", raise_exception);
    env.add_filter("tojson", tojson);
    env.add_filter("fromjson", fromjson);
    env.add_function("strftime_now", strftime_now);
    env.add_template_owned("chat_template", template)?;

    let compiled = Arc::new(env);
    let mut cache = CHAT_TEMPLATE_ENV_CACHE.lock();
    if let Some(existing) = cache.get(resolved_template) {
        return Ok(Arc::clone(existing));
    }
    if cache.len() >= CHAT_TEMPLATE_ENV_CACHE_CAP {
        cache.shift_remove_index(0);
    }
    cache.insert(resolved_template.to_string(), Arc::clone(&compiled));
    Ok(compiled)
}

#[allow(clippy::too_many_arguments)]
pub fn apply_chat_template_to(
    mut messages: Vec<IndexMap<String, MessageContent>>,
    add_generation_prompt: bool,
    enable_thinking: Option<bool>,
    reasoning_effort: Option<ReasoningEffort>,
    preserve_thinking: Option<bool>,
    template: &ChatTemplateValue,
    bos_tok: Option<String>,
    eos_tok: Option<String>,
    unk_tok: Option<String>,
    tools: Vec<Tool>,
) -> Result<String> {
    #[derive(Serialize, Deserialize)]
    struct UntaggedContent(#[serde(with = "either::serde_untagged")] MessageContent);

    // Resolve template string early so we can check for Gemma 4 format
    let resolved_template = match &template.0 {
        Either::Left(x) => x.clone(),
        Either::Right(map) => {
            let has_tool_use = map.iter().any(|t| {
                t.get("name").is_some_and(|name| name == "tool_use") || t.contains_key("tool_use")
            });
            let must_use_tool_template = !tools.is_empty();

            if must_use_tool_template && !has_tool_use {
                anyhow::bail!(
                    "Tools were provided but this chat template does not handle tool usage"
                );
            }

            let mut found_template = None;
            for t in map {
                let name = t.get("name");
                if let Some(name) = name {
                    found_template = Some(t["template"].clone());
                    #[allow(clippy::if_same_then_else)]
                    if name == "tool_use" && !tools.is_empty() {
                        break;
                    } else if name == "default" && !must_use_tool_template {
                        break;
                    }
                } else if t.contains_key("tool_use") && !tools.is_empty() {
                    found_template = Some(t["tool_use"].clone());
                    break;
                } else if t.contains_key("default") && !must_use_tool_template {
                    found_template = Some(t["default"].clone());
                    break;
                }
            }

            found_template.ok_or_else(|| anyhow::anyhow!("Chat template does not contain a `tool_use` or `default` key. Please ensure it contains at least a `default` key, although `tool_use` should be specified for using tools."))?
        }
    };

    normalize_developer_and_system_messages(&mut messages, &resolved_template);

    // Pre-process tool_call arguments from JSON strings into objects for templates
    // that iterate `arguments | items` / `arguments is mapping` (Qwen3.5/Zen 7 XML tools)
    // or Gemma 4 `<|"|>`.
    if expects_dict_tool_arguments(&resolved_template) {
        let strict_dict = !is_gemma4_tool_template(&resolved_template)
            && (resolved_template.contains("Expected dict")
                || resolved_template.contains("arguments|items")
                || resolved_template.contains("arguments | items")
                || resolved_template.contains("arguments.items()")
                || (resolved_template.contains("<function=")
                    && resolved_template.contains("<parameter=")));
        parse_tool_call_arguments(&mut messages, strict_dict);
    }
    if is_gemma4_tool_template(&resolved_template) {
        preprocess_gemma4_tool_messages(&mut messages);
    }

    let mut new_messages = Vec::new();
    for message in messages {
        let mut new_message = IndexMap::new();
        for (k, v) in message {
            new_message.insert(k, UntaggedContent(v));
        }
        new_messages.push(new_message);
    }

    let env = get_or_compile_chat_env(&resolved_template)?;
    let tmpl = env.get_template("chat_template")?;

    let date = chrono::Utc::now();
    let date_string = date.format("%d, %B, %Y").to_string();

    let reasoning_effort = defined(template_effort(reasoning_effort, &resolved_template));
    let preserve_thinking = defined(preserve_thinking);

    // Detect builtin tools from the tools list
    // Known builtin tools for GPT-OSS/Harmony format: "browser", "python"
    // Known builtin tools for Llama 3.x: "wolfram_alpha", "web_search", "brave_search", "python", "code_interpreter"
    let builtin_tool_names = [
        "browser",
        "python",
        "code_interpreter",
        "web_search",
        "brave_search",
        "wolfram_alpha",
    ];
    let builtin_tools: Vec<&str> = tools
        .iter()
        .filter_map(|t| {
            let name = t.function.name.as_str();
            if builtin_tool_names.contains(&name) {
                Some(name)
            } else {
                None
            }
        })
        .collect();

    let is_gemma4 = is_gemma4_tool_template(&resolved_template);

    let mut rendered = if tools.is_empty() {
        tmpl.render(context! {
            messages => new_messages,
            add_generation_prompt => add_generation_prompt,
            bos_token => bos_tok,
            eos_token => eos_tok,
            unk_token => unk_tok,
            date_string => date_string,
            enable_thinking => enable_thinking.unwrap_or(DEFAULT_ENABLE_THINKING),
            reasoning_effort => reasoning_effort,
            preserve_thinking => preserve_thinking,
        })?
    } else {
        tmpl.render(context! {
            messages => new_messages,
            add_generation_prompt => add_generation_prompt,
            bos_token => bos_tok,
            eos_token => eos_tok,
            unk_token => unk_tok,
            xml_tools => tools.clone(), // SmolLM3
            tools => tools,
            builtin_tools => builtin_tools,
            date_string => date_string,
            enable_thinking => enable_thinking.unwrap_or(DEFAULT_ENABLE_THINKING),
            reasoning_effort => reasoning_effort,
            preserve_thinking => preserve_thinking,
        })?
    };

    // Gemma 4 fix: when tool_responses are in a user turn (the correct
    // format), the template's generation-prompt logic skips `<|turn>model\n`
    // because it checks `prev_message_type != 'tool_response'`.  But the
    // training data ALWAYS has `<|turn>model\n` before the model generates.
    // Append it when the template left it out.
    if is_gemma4 && add_generation_prompt && rendered.ends_with("<tool_response|>") {
        rendered.push_str("<|turn>model\n");
    }

    Ok(rendered)
}

#[cfg(test)]
mod tests {
    use either::Either;
    use indexmap::IndexMap;
    use serde_json::Value;

    use super::{
        apply_chat_template_to, preprocess_gemma4_tool_messages, ChatTemplateValue,
        GenerationConfig, DEFAULT_ENABLE_THINKING,
    };
    use crate::{MessageContent, ReasoningEffort};

    fn render(
        template: &str,
        enable_thinking: Option<bool>,
        effort: Option<ReasoningEffort>,
        preserve_thinking: Option<bool>,
    ) -> anyhow::Result<String> {
        apply_chat_template_to(
            vec![user_text_message("hi")],
            true,
            enable_thinking,
            effort,
            preserve_thinking,
            &ChatTemplateValue(Either::Left(template.to_string())),
            None,
            None,
            None,
            vec![],
        )
    }

    /// The effort check Qwen3.8's template makes (`xhigh|medium|low`, raise otherwise, default
    /// `xhigh`), cut down to the part that matters here.
    const XHIGH_TEMPLATE: &str = "{%- set effort = reasoning_effort if reasoning_effort is defined else 'xhigh' -%}{%- if effort not in ['xhigh', 'medium', 'low'] -%}{{ raise_exception('Unexpected reasoning effort ' ~ effort) }}{%- endif -%}{{ effort }}";

    /// gpt-oss names `low|medium|high` and defaults to medium.
    const HIGH_TEMPLATE: &str = "{%- if reasoning_effort is not defined -%}{%- set reasoning_effort = 'medium' -%}{%- endif -%}Reasoning: {{ reasoning_effort }}";

    /// Zen 7 names `xhigh|high|low|off` (aliasing `medium` -> `high`) and defaults to `high`.
    const ZEN7_TEMPLATE: &str = "{%- set reasoning_effort = reasoning_effort | default(none) -%}{%- if reasoning_effort == 'medium' -%}{%- set reasoning_effort = 'high' -%}{%- endif -%}{%- if reasoning_effort is not none and reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}{{ raise_exception('Unexpected reasoning effort ' ~ reasoning_effort) }}{%- endif -%}{%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}{{ effort }}";

    /// Older Zen 7 template without a `'medium'` branch (accepts only `xhigh|high|low|off`).
    const ZEN7_NO_MEDIUM_TEMPLATE: &str = "{%- set reasoning_effort = reasoning_effort | default(none) -%}{%- if reasoning_effort is not none and reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}{{ raise_exception('Unexpected reasoning effort ' ~ reasoning_effort) }}{%- endif -%}{%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}{{ effort }}";

    #[test]
    fn effort_is_named_the_way_the_template_names_it() {
        let cases = [
            (None, "xhigh", "Reasoning: medium", "high", "high"),
            (
                Some(ReasoningEffort::Low),
                "low",
                "Reasoning: low",
                "low",
                "low",
            ),
            (
                Some(ReasoningEffort::Medium),
                "medium",
                "Reasoning: medium",
                "high",
                "high",
            ),
            (
                Some(ReasoningEffort::High),
                "xhigh",
                "Reasoning: high",
                "high",
                "high",
            ),
            (
                Some(ReasoningEffort::XHigh),
                "xhigh",
                "Reasoning: high",
                "xhigh",
                "xhigh",
            ),
        ];
        for (effort, qwen38, gptoss, zen7, zen7_strict) in cases {
            assert_eq!(render(XHIGH_TEMPLATE, None, effort, None).unwrap(), qwen38);
            assert_eq!(render(HIGH_TEMPLATE, None, effort, None).unwrap(), gptoss);
            assert_eq!(render(ZEN7_TEMPLATE, None, effort, None).unwrap(), zen7);
            assert_eq!(
                render(ZEN7_NO_MEDIUM_TEMPLATE, None, effort, None).unwrap(),
                zen7_strict
            );
        }

        let mk_ct = |tpl: &str| super::ChatTemplate {
            chat_template: Some(ChatTemplateValue(Either::Left(tpl.to_string()))),
            ..Default::default()
        };
        assert_eq!(mk_ct(XHIGH_TEMPLATE).default_reasoning_effort(), "xhigh");
        assert_eq!(mk_ct(HIGH_TEMPLATE).default_reasoning_effort(), "medium");
        assert_eq!(mk_ct(ZEN7_TEMPLATE).default_reasoning_effort(), "high");
        assert_eq!(
            mk_ct(ZEN7_NO_MEDIUM_TEMPLATE).default_reasoning_effort(),
            "high"
        );
    }

    #[test]
    fn unset_template_controls_are_undefined() {
        let template = "{{ 'P' if preserve_thinking is defined else 'p' }}{{ preserve_thinking }}|{{ 'E' if reasoning_effort is defined else 'e' }}";
        assert_eq!(
            render(template, None, None, None).unwrap(),
            "p|E",
            "a template without xhigh keeps the medium default"
        );
        assert_eq!(
            render(&format!("{template}{{# xhigh #}}"), None, None, None).unwrap(),
            "p|e"
        );
        // minijinja >= 2.22 (mitsuhiko/minijinja#913) renders booleans like Python Jinja2 (`True`/`False`).
        assert_eq!(
            render(template, None, None, Some(false)).unwrap(),
            "PFalse|E"
        );
    }

    fn user_text_message(text: &str) -> IndexMap<String, MessageContent> {
        IndexMap::from([
            ("role".to_string(), Either::Left("user".to_string())),
            ("content".to_string(), Either::Left(text.to_string())),
        ])
    }

    #[test]
    fn unspecified_thinking_enables_template_thinking() {
        let template = ChatTemplateValue(Either::Left(
            "{% if enable_thinking is defined and enable_thinking %}<|think|>{% endif %}{{ bos_token }}{{ messages[0]['content'] }}".to_string(),
        ));
        let messages = vec![user_text_message("hello")];

        let rendered = apply_chat_template_to(
            messages,
            false,
            None,
            None,
            None,
            &template,
            Some("<bos>".to_string()),
            None,
            None,
            vec![],
        )
        .unwrap();
        let enabled = apply_chat_template_to(
            vec![user_text_message("hello")],
            false,
            Some(true),
            None,
            None,
            &template,
            Some("<bos>".to_string()),
            None,
            None,
            vec![],
        )
        .unwrap();

        const { assert!(DEFAULT_ENABLE_THINKING) };
        assert_eq!(rendered, "<|think|><bos>hello");
        assert_eq!(rendered, enabled);
    }

    #[test]
    fn generation_config_exposes_sampling_defaults() {
        let config: GenerationConfig = serde_json::from_str(
            r#"{
                "do_sample": true,
                "temperature": 1.0,
                "top_k": 32,
                "top_p": 0.9,
                "min_p": 0.05,
                "repetition_penalty": 1.1,
                "max_new_tokens": 512
            }"#,
        )
        .unwrap();

        let defaults = config.generation_defaults().unwrap();
        assert_eq!(defaults.do_sample, Some(true));
        assert_eq!(defaults.temperature, Some(1.0));
        assert_eq!(defaults.top_k, Some(32));
        assert_eq!(defaults.top_p, Some(0.9));
        assert_eq!(defaults.min_p, Some(0.05));
        assert_eq!(defaults.repetition_penalty, Some(1.1));
        assert_eq!(defaults.max_new_tokens, Some(512));
    }

    fn assistant_message_with_tool_calls() -> IndexMap<String, MessageContent> {
        let mut tc_map = IndexMap::new();
        tc_map.insert("id".to_string(), Value::String("call-1".to_string()));
        tc_map.insert("type".to_string(), Value::String("function".to_string()));
        let mut func = serde_json::Map::new();
        func.insert("name".to_string(), Value::String("get_weather".to_string()));
        func.insert(
            "arguments".to_string(),
            Value::String(r#"{"city":"Boston"}"#.to_string()),
        );
        tc_map.insert("function".to_string(), Value::Object(func));

        IndexMap::from([
            ("role".to_string(), Either::Left("assistant".to_string())),
            (
                "content".to_string(),
                Either::Left(
                    r#"{"name":"get_weather","arguments":"{\"city\":\"Boston\"}"}"#.to_string(),
                ),
            ),
            ("tool_calls".to_string(), Either::Right(vec![tc_map])),
        ])
    }

    fn tool_result_message(name: &str, content: &str) -> IndexMap<String, MessageContent> {
        IndexMap::from([
            ("role".to_string(), Either::Left("tool".to_string())),
            ("name".to_string(), Either::Left(name.to_string())),
            ("content".to_string(), Either::Left(content.to_string())),
        ])
    }

    #[test]
    fn gemma4_preprocess_creates_user_msg_for_tool_responses() {
        let mut messages = vec![
            user_text_message("What's the weather?"),
            assistant_message_with_tool_calls(),
            tool_result_message("get_weather", r#"{"temp":72}"#),
        ];

        preprocess_gemma4_tool_messages(&mut messages);

        // Tool message replaced by a user message with tool_responses
        assert_eq!(messages.len(), 3);
        // Assistant message should NOT have tool_responses
        assert!(!messages[1].contains_key("tool_responses"));
        // Content should be cleared (had tool_calls)
        let content = messages[1].get("content").unwrap();
        assert_eq!(content, &Either::Left(String::new()));
        // New user message should have tool_responses
        let role = messages[2].get("role").unwrap();
        assert_eq!(role, &Either::Left("user".to_string()));
        assert!(messages[2].contains_key("tool_responses"));
    }

    #[test]
    fn gemma4_preprocess_tool_response_has_correct_structure() {
        let mut messages = vec![
            user_text_message("hi"),
            assistant_message_with_tool_calls(),
            tool_result_message("get_weather", r#"{"temp":72}"#),
        ];

        preprocess_gemma4_tool_messages(&mut messages);

        let tool_responses = match messages[2].get("tool_responses").unwrap() {
            Either::Right(v) => v,
            _ => panic!("Expected Either::Right"),
        };
        assert_eq!(tool_responses.len(), 1);
        assert_eq!(tool_responses[0]["name"], "get_weather");
        // Content was valid JSON → parsed into a Value, not a string
        assert_eq!(tool_responses[0]["response"]["temp"], 72);
    }

    #[test]
    fn gemma4_parse_tool_call_arguments_converts_json_string_to_object() {
        let mut messages = vec![
            user_text_message("call something"),
            assistant_message_with_tool_calls(),
        ];
        // Before: arguments is a JSON string
        if let Some(Either::Right(ref tcs)) = messages[1].get("tool_calls") {
            let func = tcs[0].get("function").unwrap();
            assert!(func.get("arguments").unwrap().is_string());
        }

        super::parse_gemma4_tool_call_arguments(&mut messages);

        // After: arguments should be a parsed object
        if let Some(Either::Right(ref tcs)) = messages[1].get("tool_calls") {
            let func = tcs[0].get("function").unwrap();
            let args = func.get("arguments").unwrap();
            assert!(args.is_object(), "arguments should be parsed to object");
            assert_eq!(args.get("city").unwrap(), "Boston");
        } else {
            panic!("expected tool_calls");
        }
    }

    #[test]
    fn gemma4_preprocess_multiple_tool_messages() {
        let mut messages = vec![
            user_text_message("hi"),
            assistant_message_with_tool_calls(),
            tool_result_message("get_weather", r#"{"temp":72}"#),
            tool_result_message("get_forecast", "sunny"),
        ];

        preprocess_gemma4_tool_messages(&mut messages);

        // assistant + one user msg replaces the two tool msgs
        assert_eq!(messages.len(), 3);
        let tool_responses = match messages[2].get("tool_responses").unwrap() {
            Either::Right(v) => v,
            _ => panic!("Expected Either::Right"),
        };
        assert_eq!(tool_responses.len(), 2);
        assert_eq!(tool_responses[0]["name"], "get_weather");
        assert_eq!(tool_responses[1]["name"], "get_forecast");
        // Non-JSON content falls back to string
        assert_eq!(tool_responses[1]["response"], "sunny");
    }

    #[test]
    fn gemma4_preprocess_no_tool_messages_is_noop() {
        let mut messages = vec![
            user_text_message("hello"),
            IndexMap::from([
                ("role".to_string(), Either::Left("assistant".to_string())),
                ("content".to_string(), Either::Left("hi there".to_string())),
            ]),
        ];
        let original_len = messages.len();

        preprocess_gemma4_tool_messages(&mut messages);

        assert_eq!(messages.len(), original_len);
    }

    #[test]
    fn gemma4_preprocess_tool_without_name_defaults_to_unknown() {
        let mut messages = vec![
            user_text_message("hi"),
            assistant_message_with_tool_calls(),
            // Tool message without "name" field
            IndexMap::from([
                ("role".to_string(), Either::Left("tool".to_string())),
                ("content".to_string(), Either::Left("result".to_string())),
            ]),
        ];

        preprocess_gemma4_tool_messages(&mut messages);

        let tool_responses = match messages[2].get("tool_responses").unwrap() {
            Either::Right(v) => v,
            _ => panic!("Expected Either::Right"),
        };
        assert_eq!(tool_responses[0]["name"], "unknown");
    }

    #[test]
    fn generation_config_keeps_omitted_sampling_fields_unset() {
        let config: GenerationConfig = serde_json::from_str(
            r#"{
                "do_sample": true,
                "temperature": 1.0
            }"#,
        )
        .unwrap();

        let defaults = config.generation_defaults().unwrap();
        assert_eq!(defaults.do_sample, Some(true));
        assert_eq!(defaults.temperature, Some(1.0));
        assert_eq!(defaults.top_k, None);
        assert_eq!(defaults.top_p, None);
        assert_eq!(defaults.repetition_penalty, None);
        assert_eq!(defaults.max_new_tokens, None);
        assert_eq!(defaults.max_length, None);
    }

    #[test]
    fn developer_role_and_xml_tool_arguments_render_on_strict_templates() {
        let strict_tpl = ChatTemplateValue(Either::Left(
            "{%- if messages[0].role == 'system' %}<sys>{{ messages[0].content }}</sys>{%- endif %}\
             {%- for message in messages %}\
             {%- if message.role == 'system' %}{%- if not loop.first %}{{ raise_exception('System message must be at the beginning.') }}{%- endif %}\
             {%- elif message.role == 'user' %}<u:{{ message.content }}>\
             {%- elif message.role == 'assistant' %}<a:{%- if message.tool_calls %}{%- for tc in message.tool_calls %}{% set tc = tc.function %}{{ tc.name }}:{% for k, v in tc.arguments|items %}{{ k }}={{ v }}{% endfor %}{% endfor %}{%- endif %}>\
             {%- elif message.role == 'tool' %}<t:{{ message.content }}>\
             {%- else %}{{ raise_exception('Unexpected message role.') }}{%- endif %}\
             {%- endfor %}"
                .to_string(),
        ));
        let messages = vec![
            IndexMap::from([
                ("role".to_string(), Either::Left("system".to_string())),
                (
                    "content".to_string(),
                    Either::Left("base instructions".to_string()),
                ),
            ]),
            IndexMap::from([
                ("role".to_string(), Either::Left("developer".to_string())),
                (
                    "content".to_string(),
                    Either::Left("sandbox rules".to_string()),
                ),
            ]),
            user_text_message("run ls"),
            assistant_message_with_tool_calls(),
            IndexMap::from([
                ("role".to_string(), Either::Left("tool".to_string())),
                ("content".to_string(), Either::Left("ok".to_string())),
            ]),
        ];
        let rendered = apply_chat_template_to(
            messages,
            true,
            None,
            None,
            None,
            &strict_tpl,
            None,
            None,
            None,
            Vec::new(),
        )
        .expect("developer role and string tool arguments must render cleanly");
        assert!(rendered.contains("<sys>base instructions\n\nsandbox rules</sys>"));
        assert!(rendered.contains("get_weather:city=Boston"));
    }

    #[test]
    fn generation_tags_with_whitespace_trimming_render_cleanly() {
        let tpl = ChatTemplateValue(Either::Left(
            "{%- for message in messages %}\
             {{- '<|im_start|>' + message.role + '\\n' }}\n        \
             {%- generation %}\n        \
             {{- message.content }}\n        \
             {%- endgeneration %}\n        \
             {{- '<|im_end|>\\n' }}\n\
             {%- endfor %}"
                .to_string(),
        ));
        let assistant_msg = IndexMap::from([
            ("role".to_string(), Either::Left("assistant".to_string())),
            ("content".to_string(), Either::Left("world".to_string())),
        ]);
        let rendered = apply_chat_template_to(
            vec![user_text_message("hello"), assistant_msg],
            false,
            None,
            None,
            None,
            &tpl,
            None,
            None,
            None,
            Vec::new(),
        )
        .expect("{%- generation %} / {%- endgeneration %} must render cleanly");
        assert_eq!(
            rendered,
            "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\nworld<|im_end|>\n"
        );
    }

    #[test]
    fn minijinja_2_22_features_and_env_cache_parity() {
        let tpl = ChatTemplateValue(Either::Left(
            "{%- for m in messages %}\
             {%- if m.role == 'skip' %}{% continue %}{% endif %}\
             {%- if m.role == 'stop' %}{% break %}{% endif %}\
             {%- if loop.previtem is defined and loop.previtem.role == m.role %}[same]{% endif %}\
             <{{ m.role }}:{{ m.content|urlencode }}>\
             {%- if loop.nextitem is defined and loop.nextitem.role == 'stop' %}[end]{% endif %}\
             {%- endfor %}"
                .to_string(),
        ));
        let msgs = vec![
            IndexMap::from([
                ("role".to_string(), Either::Left("skip".to_string())),
                ("content".to_string(), Either::Left("ignored".to_string())),
            ]),
            user_text_message("hello world"),
            IndexMap::from([
                ("role".to_string(), Either::Left("user".to_string())),
                ("content".to_string(), Either::Left("a&b".to_string())),
            ]),
            IndexMap::from([
                ("role".to_string(), Either::Left("stop".to_string())),
                ("content".to_string(), Either::Left("halt".to_string())),
            ]),
            user_text_message("unreachable"),
        ];
        let first = apply_chat_template_to(
            msgs.clone(),
            false,
            None,
            None,
            None,
            &tpl,
            None,
            None,
            None,
            Vec::new(),
        )
        .unwrap();
        let second = apply_chat_template_to(
            msgs,
            false,
            None,
            None,
            None,
            &tpl,
            None,
            None,
            None,
            Vec::new(),
        )
        .unwrap();
        assert_eq!(first, "<user:hello%20world>[same]<user:a%26b>[end]");
        assert_eq!(first, second);
    }

    /// Regression test for Engine #192: Zen 7's chat_template.jinja uses `arguments | items`
    /// (with spaces) and raises `Unexpected argument types. Expected dict.` when `arguments` is
    /// still a JSON string, and accepts `('xhigh', 'high', 'low', 'off')` (no `'medium'`).
    #[test]
    fn zen7_multiturn_tool_calls_and_results_render_cleanly() {
        let zen7_tpl = ChatTemplateValue(Either::Left(
            r#"{%- macro render_tool_calls(tool_calls) -%}
{%- for tool_call in tool_calls -%}
{%- if tool_call.function is mapping -%}
{%- set name = tool_call.function.get('name', '') -%}
{%- set arguments = tool_call.function.get('arguments') -%}
{%- else -%}
{%- set name = tool_call.get('name', '') -%}
{%- set arguments = tool_call.get('arguments') -%}
{%- endif -%}
{{- '<tool_call>\n<function=' ~ name ~ '>\n' -}}
{%- if arguments is mapping -%}
{%- for arg_name, arg_value in arguments | items -%}
{{- '<parameter=' ~ arg_name ~ '>\n' ~ (arg_value if arg_value is string else arg_value | tojson) ~ '\n</parameter>\n' -}}
{%- endfor -%}
{%- elif arguments is not none and (arguments is not string or (arguments | trim) != '') -%}
{{- raise_exception('Unexpected argument types. Expected dict.') -}}
{%- endif -%}
{{- '</function>\n</tool_call>' -}}
{%- endfor -%}
{%- endmacro -%}
{%- set reasoning_effort = reasoning_effort | default(none) -%}
{%- if reasoning_effort is not none and reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}
{{- raise_exception('Unexpected reasoning effort ' ~ reasoning_effort) -}}
{%- endif -%}
{%- for message in messages -%}
{%- if message.role == 'assistant' -%}
<|im_start|>assistant
<think>{{ message.reasoning_content | default('') }}</think>{{ message.content | default('') }}{%- if message.tool_calls %}{{ render_tool_calls(message.tool_calls) }}{% endif %}<|im_end|>
{%- elif message.role == 'tool' -%}
<|im_start|>tool
{{ message.content | default('') }}<|im_end|>
{%- else -%}
<|im_start|>{{ message.role }}
{{ message.content | default('') }}<|im_end|>
{%- endif -%}
{%- endfor -%}"#
                .to_string(),
        ));

        let make_tc = |id: &str, name: &str, args: &str| {
            let mut func = serde_json::Map::new();
            func.insert("name".to_string(), Value::String(name.to_string()));
            func.insert("arguments".to_string(), Value::String(args.to_string()));
            IndexMap::from([
                ("id".to_string(), Value::String(id.to_string())),
                ("type".to_string(), Value::String("function".to_string())),
                ("function".to_string(), Value::Object(func)),
            ])
        };

        // Multi-turn: 2 tool calls (one JSON object, one empty string, one malformed) +
        // reasoning_content + tool responses + orphan tool result + ReasoningEffort::Medium.
        let messages = vec![
            user_text_message("Check Tokyo and empty ping."),
            IndexMap::from([
                ("role".to_string(), Either::Left("assistant".to_string())),
                ("content".to_string(), Either::Left(String::new())),
                (
                    "reasoning_content".to_string(),
                    Either::Left("Need weather and ping.".to_string()),
                ),
                (
                    "tool_calls".to_string(),
                    Either::Right(vec![
                        make_tc("call_1", "get_weather", r#"{"city":"Tokyo","unit":"c"}"#),
                        make_tc("call_2", "ping", ""),
                        make_tc("call_3", "raw_call", "not-valid-json"),
                    ]),
                ),
            ]),
            IndexMap::from([
                ("role".to_string(), Either::Left("tool".to_string())),
                (
                    "tool_call_id".to_string(),
                    Either::Left("call_1".to_string()),
                ),
                (
                    "content".to_string(),
                    Either::Left(r#"{"temp":22}"#.to_string()),
                ),
            ]),
            IndexMap::from([
                ("role".to_string(), Either::Left("tool".to_string())),
                (
                    "tool_call_id".to_string(),
                    Either::Left("call_orphan".to_string()),
                ),
                ("content".to_string(), Either::Left(String::new())),
            ]),
        ];

        let rendered = apply_chat_template_to(
            messages,
            true,
            None,
            Some(ReasoningEffort::Medium),
            None,
            &zen7_tpl,
            None,
            None,
            None,
            Vec::new(),
        )
        .expect("Zen 7 multi-turn tool call template must render without HTTP 500");

        assert!(rendered.contains("<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>"));
        assert!(rendered.contains("<function=ping>\n</function>"));
        assert!(rendered
            .contains("<function=raw_call>\n<parameter=_raw>\nnot-valid-json\n</parameter>"));
        assert!(rendered.contains("<think>Need weather and ping.</think>"));
        assert!(rendered.contains("<|im_start|>tool\n{\"temp\":22}<|im_end|>"));
    }

    /// Regression test for Engine #192: Zen 7 / OrcaRouter templates using `arguments.items()`,
    /// `| fromjson`, two+ full tool turns, null/non-object arguments, and `<tool_response>` wrapping.
    #[test]
    fn zen7_two_turn_python_items_and_fromjson_templates_render_cleanly() {
        let py_items_tpl = ChatTemplateValue(Either::Left(
            r#"{%- for message in messages -%}
{%- if message.role == 'assistant' -%}
<|im_start|>assistant
{%- if message.reasoning_content %}<think>{{ message.reasoning_content }}</think>{% endif -%}{{ message.content | default('') }}
{%- if message.tool_calls -%}
{%- for tc in message.tool_calls -%}
{%- set fn = tc.function -%}
<tool_call>
<function={{ fn.name }}>
{%- for k, v in fn.arguments.items() -%}
<parameter={{ k }}>
{{ v if v is string else v | tojson }}
</parameter>
{%- endfor -%}
</function>
</tool_call>
{%- endfor -%}
{%- endif -%}<|im_end|>
{%- elif message.role == 'tool' -%}
{%- if loop.first or messages[loop.index0 - 1].role != 'tool' %}<|im_start|>user{% endif %}
<tool_response>
{{ message.content | default('') }}
</tool_response>
{%- if loop.last or messages[loop.index0 + 1].role != 'tool' %}<|im_end|>{% endif %}
{%- else -%}
<|im_start|>{{ message.role }}
{{ message.content | default('') }}<|im_end|>
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt %}<|im_start|>assistant
{% endif -%}"#
                .to_string(),
        ));

        let fromjson_tpl = ChatTemplateValue(Either::Left(
            r#"{%- for message in messages -%}
{%- if message.role == 'assistant' and message.tool_calls -%}
{%- for tc in message.tool_calls -%}
{%- set args = tc.function.arguments | fromjson -%}
<call:{{ tc.function.name }}:{%- for k, v in args | items -%}{{ k }}={{ v }};{%- endfor -%}>
{%- endfor -%}
{%- elif message.role == 'tool' -%}
<res:{{ message.content }}>
{%- endif -%}
{%- endfor -%}"#
                .to_string(),
        ));

        let make_tc_val = |id: &str, name: &str, args: Value| {
            let mut func = serde_json::Map::new();
            func.insert("name".to_string(), Value::String(name.to_string()));
            func.insert("arguments".to_string(), args);
            IndexMap::from([
                ("id".to_string(), Value::String(id.to_string())),
                ("type".to_string(), Value::String("function".to_string())),
                ("function".to_string(), Value::Object(func)),
            ])
        };

        // Two complete tool turns with parallel calls, null/array/malformed args, and grouped tool responses.
        let messages = vec![
            user_text_message("Inspect repo and run tests"),
            IndexMap::from([
                ("role".to_string(), Either::Left("assistant".to_string())),
                ("content".to_string(), Either::Left(String::new())),
                (
                    "reasoning_content".to_string(),
                    Either::Left("Turn 1: read Cargo.toml and check status.".to_string()),
                ),
                (
                    "tool_calls".to_string(),
                    Either::Right(vec![
                        make_tc_val(
                            "call_1",
                            "read_file",
                            Value::String(r#"{"path":"Cargo.toml"}"#.to_string()),
                        ),
                        make_tc_val("call_2", "git_status", Value::Null),
                    ]),
                ),
            ]),
            IndexMap::from([
                ("role".to_string(), Either::Left("tool".to_string())),
                (
                    "tool_call_id".to_string(),
                    Either::Left("call_1".to_string()),
                ),
                (
                    "content".to_string(),
                    Either::Left("[workspace]".to_string()),
                ),
            ]),
            IndexMap::from([
                ("role".to_string(), Either::Left("tool".to_string())),
                (
                    "tool_call_id".to_string(),
                    Either::Left("call_2".to_string()),
                ),
                ("content".to_string(), Either::Left("clean".to_string())),
            ]),
            IndexMap::from([
                ("role".to_string(), Either::Left("assistant".to_string())),
                ("content".to_string(), Either::Left(String::new())),
                (
                    "tool_calls".to_string(),
                    Either::Right(vec![
                        make_tc_val(
                            "call_3",
                            "run_cmd",
                            Value::String(r#"["cargo","test"]"#.to_string()),
                        ),
                        make_tc_val(
                            "call_4",
                            "raw_cmd",
                            Value::String("unterminated{".to_string()),
                        ),
                    ]),
                ),
            ]),
            IndexMap::from([
                ("role".to_string(), Either::Left("tool".to_string())),
                (
                    "tool_call_id".to_string(),
                    Either::Left("call_3".to_string()),
                ),
                ("content".to_string(), Either::Left("ok".to_string())),
            ]),
        ];

        let rendered_py = apply_chat_template_to(
            messages.clone(),
            true,
            None,
            None,
            None,
            &py_items_tpl,
            None,
            None,
            None,
            Vec::new(),
        )
        .expect("Zen 7 arguments.items() 2-turn tool template must render cleanly");

        assert!(rendered_py
            .contains("<function=read_file><parameter=path>\nCargo.toml\n</parameter></function>"));
        assert!(rendered_py.contains("<function=git_status></function>"));
        assert!(rendered_py.contains(
            "<function=run_cmd><parameter=_raw>\n[\"cargo\",\"test\"]\n</parameter></function>"
        ));
        assert!(rendered_py.contains(
            "<function=raw_cmd><parameter=_raw>\nunterminated{\n</parameter></function>"
        ));
        assert!(rendered_py.contains("<tool_response>\n[workspace]\n</tool_response>"));
        assert!(rendered_py.contains("<tool_response>\nclean\n</tool_response>"));

        let rendered_fromjson = apply_chat_template_to(
            vec![
                user_text_message("hi"),
                IndexMap::from([
                    ("role".to_string(), Either::Left("assistant".to_string())),
                    ("content".to_string(), Either::Left(String::new())),
                    (
                        "tool_calls".to_string(),
                        Either::Right(vec![make_tc_val(
                            "c1",
                            "search",
                            Value::String(r#"{"q":"zen7"}"#.to_string()),
                        )]),
                    ),
                ]),
                IndexMap::from([
                    ("role".to_string(), Either::Left("tool".to_string())),
                    ("content".to_string(), Either::Left("found".to_string())),
                ]),
            ],
            false,
            None,
            None,
            None,
            &fromjson_tpl,
            None,
            None,
            None,
            Vec::new(),
        )
        .expect("fromjson filter must work for both raw JSON strings and pre-parsed dicts");
        assert_eq!(rendered_fromjson, "<call:search:q=zen7;><res:found>");
    }

    /// Full #192 agent execution lifecycle test: 3+ assistant/tool turns, parallel tool calls
    /// with distinct IDs, streamed argument replay, mid-stream cancellation (empty assistant turn),
    /// context reuse across turns, malformed tool JSON/responses, and orphan tool results.
    #[test]
    fn zen7_full_agent_lifecycle_3plus_turns_cancellation_reuse_and_malformed() {
        let zen7_tpl = ChatTemplateValue(Either::Left(
            r#"{%- for message in messages -%}
{%- if message.role == 'assistant' -%}
<|im_start|>assistant
{%- if message.reasoning_content %}<think>{{ message.reasoning_content }}</think>{% endif -%}{{ message.content | default('') }}
{%- if message.tool_calls -%}
{%- for tc in message.tool_calls -%}
{%- set fn = tc.function -%}
<tool_call id="{{ tc.id }}">
<function={{ fn.name }}>
{%- for k, v in fn.arguments | items -%}
<parameter={{ k }}>{{ v if v is string else v | tojson }}</parameter>
{%- endfor -%}
</function>
</tool_call>
{%- endfor -%}
{%- endif -%}<|im_end|>
{%- elif message.role == 'tool' -%}
<|im_start|>user
<tool_response id="{{ message.tool_call_id | default('') }}">{{ message.content | default('') }}</tool_response><|im_end|>
{%- else -%}
<|im_start|>{{ message.role }}
{{ message.content | default('') }}<|im_end|>
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt %}<|im_start|>assistant
{% endif -%}"#
                .to_string(),
        ));

        let make_tc = |id: &str, name: &str, args: Value| {
            let mut func = serde_json::Map::new();
            func.insert("name".to_string(), Value::String(name.to_string()));
            func.insert("arguments".to_string(), args);
            IndexMap::from([
                ("id".to_string(), Value::String(id.to_string())),
                ("type".to_string(), Value::String("function".to_string())),
                ("function".to_string(), Value::Object(func)),
            ])
        };

        // Reassemble streamed argument fragments for Turn 1 parallel call
        let streamed_arg = ["{\"ci", "ty\":\"To", "kyo\",\"unit\":\"c\"}"].concat();

        let messages = vec![
            // Turn 1: user -> parallel tool calls (call_p1, call_p2) -> 2 tool responses
            user_text_message("Check Tokyo weather and disk usage."),
            IndexMap::from([
                ("role".to_string(), Either::Left("assistant".to_string())),
                ("content".to_string(), Either::Left(String::new())),
                (
                    "reasoning_content".to_string(),
                    Either::Left("Turn 1 parallel dispatch".to_string()),
                ),
                (
                    "tool_calls".to_string(),
                    Either::Right(vec![
                        make_tc("call_p1", "get_weather", Value::String(streamed_arg)),
                        make_tc(
                            "call_p2",
                            "disk_usage",
                            Value::String(r#"{"path":"/"}"#.to_string()),
                        ),
                    ]),
                ),
            ]),
            IndexMap::from([
                ("role".to_string(), Either::Left("tool".to_string())),
                (
                    "tool_call_id".to_string(),
                    Either::Left("call_p1".to_string()),
                ),
                (
                    "content".to_string(),
                    Either::Left(r#"{"temp":22}"#.to_string()),
                ),
            ]),
            IndexMap::from([
                ("role".to_string(), Either::Left("tool".to_string())),
                (
                    "tool_call_id".to_string(),
                    Either::Left("call_p2".to_string()),
                ),
                (
                    "content".to_string(),
                    Either::Left(r#"{"used_pct":41}"#.to_string()),
                ),
            ]),
            // Mid-stream cancellation (empty assistant content, no tool_calls) + context reuse
            IndexMap::from([
                ("role".to_string(), Either::Left("assistant".to_string())),
                ("content".to_string(), Either::Left(String::new())),
            ]),
            user_text_message("Continue and run diagnostics."),
            // Turn 2: malformed JSON + null args + non-object array args + orphan tool result
            IndexMap::from([
                ("role".to_string(), Either::Left("assistant".to_string())),
                ("content".to_string(), Either::Left(String::new())),
                (
                    "tool_calls".to_string(),
                    Either::Right(vec![
                        make_tc("call_m1", "diag_a", Value::String("{bad_json".to_string())),
                        make_tc("call_m2", "diag_b", Value::Null),
                        make_tc("call_m3", "diag_c", Value::String("[1,2,3]".to_string())),
                    ]),
                ),
            ]),
            IndexMap::from([
                ("role".to_string(), Either::Left("tool".to_string())),
                (
                    "tool_call_id".to_string(),
                    Either::Left("call_m1".to_string()),
                ),
                (
                    "content".to_string(),
                    Either::Left("partial_err".to_string()),
                ),
            ]),
            IndexMap::from([
                ("role".to_string(), Either::Left("tool".to_string())),
                (
                    "tool_call_id".to_string(),
                    Either::Left("call_orphan_99".to_string()),
                ),
                ("content".to_string(), Either::Left(String::new())),
            ]),
            // Turn 3: final tool call + result
            IndexMap::from([
                ("role".to_string(), Either::Left("assistant".to_string())),
                ("content".to_string(), Either::Left(String::new())),
                (
                    "tool_calls".to_string(),
                    Either::Right(vec![make_tc(
                        "call_t3",
                        "summarize",
                        Value::String(r#"{"ok":true}"#.to_string()),
                    )]),
                ),
            ]),
            IndexMap::from([
                ("role".to_string(), Either::Left("tool".to_string())),
                (
                    "tool_call_id".to_string(),
                    Either::Left("call_t3".to_string()),
                ),
                ("content".to_string(), Either::Left("done".to_string())),
            ]),
        ];

        let rendered = apply_chat_template_to(
            messages,
            true,
            None,
            None,
            None,
            &zen7_tpl,
            None,
            None,
            None,
            Vec::new(),
        )
        .expect(
            "3-turn lifecycle with cancellation, reuse, and malformed args must render cleanly",
        );

        assert!(rendered.contains(r#"<tool_call id="call_p1">"#));
        assert!(rendered.contains(r#"<tool_call id="call_p2">"#));
        assert!(rendered.contains("<parameter=city>Tokyo</parameter>"));
        assert!(rendered.contains("<parameter=path>/</parameter>"));
        assert!(rendered.contains("<parameter=_raw>{bad_json</parameter>"));
        assert!(rendered.contains("<function=diag_b></function>"));
        assert!(rendered.contains("<parameter=_raw>[1,2,3]</parameter>"));
        assert!(rendered.contains(r#"<tool_response id="call_orphan_99"></tool_response>"#));
        assert!(rendered.contains(r#"<tool_call id="call_t3">"#));
        assert!(rendered.contains(r#"<tool_response id="call_t3">done</tool_response>"#));
    }
}
