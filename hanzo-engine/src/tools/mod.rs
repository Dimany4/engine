pub(crate) mod grammar;
pub(crate) mod parsers;
mod request;
mod response;
pub mod stream;

use hanzo_ml::Result;
pub use request::*;
pub use response::*;
use serde::de::{self, Deserializer, MapAccess, Visitor};
use serde_json::{Map, Value};
use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;
pub use stream::{ToolStreamState, ToolStreamStep};
use uuid::Uuid;

use hanzo_llm_mcp::CalledFunction;

pub use hanzo_llm_mcp::{ToolCallback, ToolCallbackWithTool};

/// Collection of callbacks keyed by tool name.
pub type ToolCallbacks = HashMap<String, Arc<ToolCallback>>;

/// Collection of callbacks with their tool definitions keyed by tool name.
pub type ToolCallbacksWithTools = HashMap<String, ToolCallbackWithTool>;

/// The refusal for a request that had to call a tool and did not.
pub const FORCED_CALL_DECLINED: &str = "tool_choice required a call and the model did not name a function: retry, or name the function in tool_choice";

fn contains_tool_call_prefix(prefix: &str) -> bool {
    parsers::contains_tool_call_prefix(prefix)
}

pub struct ToolCallingMatcher {
    tool_choice: ToolChoice,
    known_tool_names: Option<std::collections::HashSet<String>>,
    tools: Option<Arc<Vec<crate::Tool>>>,
    /// The model writes calls as Qwen XML, which the JSON call grammar would corrupt.
    xml: bool,
    /// Whether the request permits emitting multiple tool calls in a single turn.
    parallel_tool_calls: bool,
}

// Same as CalledFunction, but has different cases for variations on the names
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct CalledFunctionParameters {
    #[serde(alias = "function")]
    pub name: String,
    #[serde(alias = "arguments", deserialize_with = "flexible_args")]
    pub parameters: Value,
}

// Accept either `{...}` **or** a `"stringified { ... }"`
fn flexible_args<'de, D>(d: D) -> std::result::Result<Value, D::Error>
where
    D: Deserializer<'de>,
{
    struct ArgVisitor;

    impl<'de> Visitor<'de> for ArgVisitor {
        type Value = Value;

        fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
            f.write_str("an object or a JSON-encoded string containing an object")
        }

        // Case 1 – the good case: already a JSON object
        fn visit_map<M>(self, mut m: M) -> std::result::Result<Self::Value, M::Error>
        where
            M: MapAccess<'de>,
        {
            let mut map = Map::new();
            while let Some((k, v)) = m.next_entry()? {
                map.insert(k, v);
            }
            Ok(Value::Object(map))
        }

        // Case 2 – got a *string*; try parsing it as JSON
        fn visit_str<E>(self, s: &str) -> std::result::Result<Self::Value, E>
        where
            E: de::Error,
        {
            serde_json::from_str(s).map_err(|e| E::custom(format!("inner JSON error: {e}")))
        }
    }

    d.deserialize_any(ArgVisitor)
}

/// Fixup potentially broken JSON
/// 1) allow/handle arguments as maps in quotations
pub(crate) fn fix_broken_json(raw: &str) -> anyhow::Result<String> {
    // Only apply the fix if both patterns match - otherwise we might corrupt valid JSON
    // where arguments is a properly escaped string or a malformed inner JSON string.
    if raw.contains(r#""arguments":"{"#) && raw.contains(r#"}"}"#) {
        // 1) Delete the opening quote that shouldn't be there
        let tmp = raw.replacen(r#""arguments":"{"#, r#""arguments":{"#, 1);
        // 2) Delete the closing quote that matches it
        let fixed = tmp.replacen(r#"}"}"#, r#"}}"#, 1);
        Ok(fixed)
    } else {
        Ok(raw.to_string())
    }
}

impl ToolCallingMatcher {
    /// `required` and a named tool both oblige the model to emit a call.
    pub fn must_call(&self) -> bool {
        matches!(self.tool_choice, ToolChoice::Tool(_) | ToolChoice::Required)
    }

    /// The opening of a forced call, written after the generation prompt so the model can only
    /// continue it: the named function, or the only tool under `required`,
    /// or the bare opener when `required` leaves several tools to choose from. Only for Qwen XML
    /// calls; `None` when no call is forced.
    pub fn forced_prefix(&self) -> Option<String> {
        const OPENER: &str = "<tool_call>\n<function=";
        let tools = self.tools();
        if !self.xml || tools.is_empty() {
            return None;
        }
        match &self.tool_choice {
            ToolChoice::Tool(tool) => Some(format!("{OPENER}{}>\n", tool.function.name)),
            ToolChoice::Required if tools.len() == 1 => {
                Some(format!("{OPENER}{}>\n", tools[0].function.name))
            }
            ToolChoice::Required => Some(OPENER.to_string()),
            ToolChoice::None | ToolChoice::Auto => None,
        }
    }

    /// Whether a complete call in `text` ends the model's turn. Qwen XML writes its calls one
    /// block after another and ends the turn itself, so the first closed block is not the last:
    /// the turn ends only when prose follows the blocks. Every other format writes all its calls
    /// as one value, complete when it parses.
    pub fn call_ends_turn(&self, text: &str) -> bool {
        const OPEN: &str = "<tool_call>";
        const CLOSE: &str = "</tool_call>";
        if !self.xml {
            return true;
        }
        let Some(at) = text.rfind(CLOSE) else {
            return true;
        };
        let after = text[at + CLOSE.len()..].trim();
        !after.is_empty() && !OPEN.starts_with(after) && !after.starts_with(OPEN)
    }

    pub fn new(tool_choice: ToolChoice, tools: Option<&[crate::Tool]>) -> anyhow::Result<Self> {
        let known_tool_names = tools.map(|t| {
            t.iter()
                .map(|tool| tool.function.name.clone())
                .collect::<std::collections::HashSet<_>>()
        });
        let tools_arc = tools.map(|t| Arc::new(t.to_vec()));
        Ok(Self {
            tool_choice,
            known_tool_names,
            tools: tools_arc,
            xml: false,
            parallel_tool_calls: true,
        })
    }

    /// Calls arrive as Qwen XML: they are parsed from the text as written, with no grammar
    /// forcing JSON after `<tool_call>`.
    pub fn with_xml_calls(mut self, xml: bool) -> Self {
        self.xml = xml;
        self
    }

    /// Controls whether multiple parallel tool calls may be emitted in one turn.
    pub fn with_parallel_tool_calls(mut self, parallel: bool) -> Self {
        self.parallel_tool_calls = parallel;
        self
    }

    /// Returns `true` when multiple parallel tool calls are permitted in one turn.
    pub fn parallel_tool_calls(&self) -> bool {
        self.parallel_tool_calls
    }

    /// Returns `true` when `tool_choice` is `None`.
    pub fn is_none_choice(&self) -> bool {
        matches!(self.tool_choice, ToolChoice::None)
    }

    /// Returns `true` when `text` starts like a bare JSON tool call (object or array) that is
    /// still incomplete and could complete into a valid call.
    pub fn could_be_raw_json_tool_prefix(&self, text: &str) -> bool {
        if self.is_none_choice() {
            return false;
        }
        let trimmed = text.trim_start();
        if !(trimmed.starts_with('{') || trimmed.starts_with('[')) {
            return false;
        }
        let (obj_possible, _) = could_be_json::<CalledFunctionParameters>(trimmed);
        let (arr_possible, _) = could_be_json::<Vec<CalledFunctionParameters>>(trimmed);
        obj_possible || arr_possible
    }

    fn tools(&self) -> &[crate::Tool] {
        self.tools.as_deref().map_or(&[], Vec::as_slice)
    }

    /// Build a tool call grammar if a known format prefix is detected in
    /// `text` and tools are available.  Returns `None` when tool choice is
    /// `None`, no format matches, or the format is not yet ready (e.g.
    /// DeepSeek before the JSON fence).
    pub fn build_tool_call_grammar(&self, text: &str) -> Option<llguidance::api::TopLevelGrammar> {
        if matches!(self.tool_choice, ToolChoice::None) || self.xml {
            return None;
        }
        let tools = self.tools.as_ref()?;
        parsers::build_tool_call_grammar(text, tools)
    }

    /// Build a pure JSON object grammar for Harmony tool call arguments.
    /// When `tool_name` identifies a tool with `strict: true`, its
    /// parameters schema is used for constrained decoding.
    /// Returns `None` when tool choice is `None` or no tools are defined.
    pub fn build_harmony_tool_grammar(
        &self,
        tool_name: Option<&str>,
    ) -> Option<llguidance::api::TopLevelGrammar> {
        if matches!(self.tool_choice, ToolChoice::None) {
            return None;
        }
        let tools = self.tools.as_ref()?;
        Some(parsers::harmony::tool_call_grammar_for_tool(
            tool_name,
            Some(tools),
        ))
    }

    // Checks if the `message_prefix` could be a tool call. If false, either
    // [`ToolChoice::None`] was selected, or the prefix could not match.
    //
    // If the start of a message could be a tool call, then it looks like an incomplete JSON of a given structure, e.g. `{"name": "foo", "param`.
    //
    // Returns a tuple of `(could_be_tool, is_complete_tool)`.
    pub fn prefix_could_be_tool(&self, message_prefix: &str) -> Result<(bool, bool)> {
        if matches!(self.tool_choice, ToolChoice::None) {
            return Ok((false, false));
        }
        let message_prefix = parsers::process_model_specific_message(message_prefix, self.tools())?;
        let message_prefix = fix_broken_json(&message_prefix).map_err(hanzo_ml::Error::msg)?;

        // Check if the prefix could be a JSON serialization of any of the following types.
        Ok([
            could_be_json::<CalledFunctionParameters>,
            could_be_json::<Vec<CalledFunctionParameters>>,
        ]
        .iter()
        .find_map(|check| {
            let (could_be_tool, is_complete_tool) = check(&message_prefix);
            if could_be_tool || is_complete_tool {
                Some((could_be_tool, is_complete_tool))
            } else {
                None
            }
        })
        .unwrap_or((contains_tool_call_prefix(&message_prefix), false)))
    }

    pub fn get_call(&self, message: &str) -> anyhow::Result<Vec<ToolCallResponse>> {
        if matches!(self.tool_choice, ToolChoice::None) {
            return Ok(Vec::new());
        }
        let message = parsers::process_model_specific_message(message, self.tools())?;
        let message = fix_broken_json(&message)?;

        let mut calls = if let Ok(deser) =
            serde_json::from_str::<CalledFunctionParameters>(&message)
        {
            let id = format!("call-{}", Uuid::new_v4());
            vec![ToolCallResponse {
                index: 0,
                id,
                tp: ToolCallType::Function,
                function: CalledFunction {
                    name: deser.name,
                    arguments: serde_json::to_string(&deser.parameters)?,
                },
            }]
        } else if let Ok(deser) = serde_json::from_str::<Vec<CalledFunctionParameters>>(&message) {
            deser
                .into_iter()
                .enumerate()
                .map(|(idx, deser)| {
                    let id = format!("call-{}", Uuid::new_v4());
                    Ok(ToolCallResponse {
                        index: idx,
                        id,
                        tp: ToolCallType::Function,
                        function: CalledFunction {
                            name: deser.name,
                            arguments: serde_json::to_string(&deser.parameters)?,
                        },
                    })
                })
                .collect::<anyhow::Result<Vec<_>>>()?
        } else if let Ok(Value::Array(items)) = serde_json::from_str::<Value>(&message) {
            // Resilient element-by-element parsing: one malformed sibling call must not
            // discard valid parallel tool calls in the same turn.
            let mut parsed = Vec::new();
            for item in items {
                match serde_json::from_value::<CalledFunctionParameters>(item) {
                    Ok(deser) => {
                        let id = format!("call-{}", Uuid::new_v4());
                        parsed.push(ToolCallResponse {
                            index: parsed.len(),
                            id,
                            tp: ToolCallType::Function,
                            function: CalledFunction {
                                name: deser.name,
                                arguments: serde_json::to_string(&deser.parameters)?,
                            },
                        });
                    }
                    Err(err) => {
                        tracing::warn!(
                            "Skipping malformed tool call element in parallel batch: {err}"
                        );
                    }
                }
            }
            parsed
        } else {
            // A call that `must_call` required and did not come is the caller's to refuse, once
            // the output is complete (`FORCED_CALL_DECLINED`); text mid-stream is not an error.
            return Ok(Vec::new());
        };

        // Filter out hallucinated tool names and keep indices contiguous (`0, 1, ...`).
        if let Some(ref known) = self.known_tool_names {
            calls.retain(|tc| {
                let valid = known.contains(&tc.function.name);
                if !valid {
                    tracing::warn!(
                        "Dropping hallucinated tool call `{}` (not in defined tools: {:?})",
                        tc.function.name,
                        known
                    );
                }
                valid
            });
            for (idx, tc) in calls.iter_mut().enumerate() {
                tc.index = idx;
            }
        }

        Ok(calls)
    }
}

/// Checks if the given prefix could be the start of, or the entire JSON serialization of a given type, `T`.
///
/// Returns a tuple of `(could_be_tool, is_entire_tool)`.
fn could_be_json<T>(text_prefix: &str) -> (bool, bool)
where
    T: serde::de::DeserializeOwned,
{
    if text_prefix.trim().is_empty() {
        return (false, false);
    }
    match serde_json::from_str::<T>(text_prefix) {
        Ok(_) => (false, true),
        // EOF show that JSON parsing was successful up to the end of the entire string.
        Err(e) if e.is_eof() => (true, false),
        _ => (false, false),
    }
}

/// Parses the tool calls in raw UTF-8 text. Returns the text unchanged when there are none; with
/// calls, the text outside them, stripped, or `None` when that is empty:
/// a call's own text is never content too.
pub fn parse_text_tools(
    raw_text: &str,
    matcher: Option<Arc<ToolCallingMatcher>>,
) -> anyhow::Result<(Option<String>, Vec<ToolCallResponse>)> {
    let Some(matcher) = matcher else {
        return Ok((Some(raw_text.to_string()), Vec::new()));
    };
    let calls = matcher.get_call(raw_text)?;
    if calls.is_empty() {
        return Ok((Some(raw_text.to_string()), calls));
    }
    let outside = parsers::outside_calls(raw_text, matcher.tools())?;
    let outside = outside.trim();
    Ok(((!outside.is_empty()).then(|| outside.to_string()), calls))
}

#[cfg(test)]
mod tests {
    use super::*;
    use hanzo_llm_mcp::{Function, ToolType};

    fn tool(name: &str) -> crate::Tool {
        crate::Tool {
            tp: ToolType::Function,
            function: Function {
                name: name.into(),
                description: None,
                parameters: None,
                strict: None,
            },
        }
    }

    fn matcher(choice: ToolChoice, tools: &[crate::Tool], xml: bool) -> ToolCallingMatcher {
        ToolCallingMatcher::new(choice, Some(tools))
            .unwrap()
            .with_xml_calls(xml)
    }

    #[test]
    fn a_forced_call_is_prefilled_with_as_much_of_the_call_as_is_decided() {
        let one = [tool("get_weather")];
        let two = [tool("get_weather"), tool("get_time")];
        let named = ToolChoice::Tool(tool("get_time"));
        assert_eq!(
            matcher(named, &two, true).forced_prefix().as_deref(),
            Some("<tool_call>\n<function=get_time>\n")
        );
        assert_eq!(
            matcher(ToolChoice::Required, &one, true)
                .forced_prefix()
                .as_deref(),
            Some("<tool_call>\n<function=get_weather>\n")
        );
        assert_eq!(
            matcher(ToolChoice::Required, &two, true)
                .forced_prefix()
                .as_deref(),
            Some("<tool_call>\n<function=")
        );
        assert_eq!(matcher(ToolChoice::Auto, &one, true).forced_prefix(), None);
        assert_eq!(matcher(ToolChoice::None, &one, true).forced_prefix(), None);
        // JSON-call templates are not prefilled, and nothing is forced without tools.
        assert_eq!(
            matcher(ToolChoice::Required, &one, false).forced_prefix(),
            None
        );
        assert_eq!(
            matcher(ToolChoice::Required, &[], true).forced_prefix(),
            None
        );
    }

    #[test]
    fn a_required_call_that_is_plain_text_parses_to_no_call() {
        let tools = [tool("get_weather")];
        let required = Arc::new(matcher(ToolChoice::Required, &tools, true));
        assert!(required.must_call());
        let (text, calls) = parse_text_tools("It is sunny.", Some(required.clone())).unwrap();
        assert_eq!(text.as_deref(), Some("It is sunny."));
        assert!(calls.is_empty());
        // A call to a tool the request did not define is dropped, not an error.
        let (_, calls) = parse_text_tools(
            "<tool_call>\n<function=launch>\n</function>\n</tool_call>",
            Some(required),
        )
        .unwrap();
        assert!(calls.is_empty());
    }

    #[test]
    fn the_content_is_the_text_outside_the_calls() {
        let tools = [tool("get_weather")];
        let auto = Arc::new(matcher(ToolChoice::Auto, &tools, true));
        let call = "<tool_call>\n<function=get_weather>\n<parameter=city>\nOslo\n</parameter>\n</function>\n</tool_call>";
        let (text, calls) =
            parse_text_tools(&format!("Checking Oslo.\n\n{call}\n"), Some(auto.clone())).unwrap();
        assert_eq!(text.as_deref(), Some("Checking Oslo."));
        assert_eq!(calls.len(), 1);
        // Only calls: no content at all.
        let (text, calls) =
            parse_text_tools(&format!("\n{call}\n{call}"), Some(auto.clone())).unwrap();
        assert_eq!(text, None);
        assert_eq!(calls.len(), 2);
        // No call: the text is untouched, whitespace included, as a stream's delta must be.
        let (text, calls) = parse_text_tools(" Hello ", Some(auto)).unwrap();
        assert_eq!(text.as_deref(), Some(" Hello "));
        assert!(calls.is_empty());
    }

    #[test]
    fn the_prefill_and_the_continuation_parse_as_one_call() {
        let tools = [tool("get_weather")];
        let forced = Arc::new(matcher(ToolChoice::Required, &tools, true));
        let prefill = forced.forced_prefix().unwrap();
        let output =
            format!("{prefill}<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>");
        let (text, calls) = parse_text_tools(&output, Some(forced)).unwrap();
        assert_eq!(text, None);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "get_weather");
        assert_eq!(calls[0].function.arguments, r#"{"city":"Paris"}"#);
    }
    const WEATHER: &str = "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>";
    const CLOCK: &str = "<tool_call>\n<function=get_time>\n<parameter=timezone>\nAsia/Tokyo\n</parameter>\n</function>\n</tool_call>";

    #[test]
    fn a_closed_call_does_not_end_a_qwen_turn_until_prose_follows() {
        let tools = [tool("get_weather")];
        let xml = matcher(ToolChoice::Auto, &tools, true);
        // Another call may follow a closed one: nothing, or the start of its opener, is no end.
        assert!(!xml.call_ends_turn(WEATHER));
        assert!(!xml.call_ends_turn(&format!("{WEATHER}\n")));
        assert!(!xml.call_ends_turn(&format!("{WEATHER}<tool")));
        assert!(!xml.call_ends_turn(&format!("{WEATHER}<tool_call>\n<function=get_ti")));
        // Prose after the calls is the end of the turn.
        assert!(xml.call_ends_turn(&format!("{WEATHER}\nDone. The weather is fine.")));
        // A format whose calls are one value ends the turn when that value parses.
        let json = matcher(ToolChoice::Auto, &tools, false);
        assert!(json.call_ends_turn(WEATHER));
    }

    #[test]
    fn parallel_calls_each_have_their_own_id_and_their_own_arguments() {
        let tools = [tool("get_weather"), tool("get_time")];
        let auto = Arc::new(matcher(ToolChoice::Auto, &tools, true));
        let (text, calls) =
            parse_text_tools(&format!("{WEATHER}{CLOCK}{WEATHER}"), Some(auto)).unwrap();
        assert_eq!(text, None);
        assert_eq!(calls.len(), 3);
        let names: Vec<_> = calls.iter().map(|c| c.function.name.as_str()).collect();
        assert_eq!(names, ["get_weather", "get_time", "get_weather"]);
        let indexes: Vec<_> = calls.iter().map(|c| c.index).collect();
        assert_eq!(indexes, [0, 1, 2]);
        let ids: std::collections::HashSet<_> = calls.iter().map(|c| c.id.as_str()).collect();
        assert_eq!(ids.len(), 3);
        assert_eq!(calls[0].function.arguments, r#"{"city":"Paris"}"#);
        assert_eq!(calls[1].function.arguments, r#"{"timezone":"Asia/Tokyo"}"#);
    }

    #[test]
    fn a_call_cut_short_is_not_a_call_and_its_siblings_still_are() {
        let tools = [tool("get_weather"), tool("get_time")];
        let auto = Arc::new(matcher(ToolChoice::Auto, &tools, true));
        // The second block never closed: only the first is a call.
        let cut = "<tool_call>\n<function=get_time>\n<parameter=timezone>\nAsia/To";
        let (_, calls) = parse_text_tools(&format!("{WEATHER}{cut}"), Some(auto.clone())).unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "get_weather");
        // A call to an unknown tool is dropped and the known one stays.
        let ghost = "<tool_call>\n<function=launch>\n</function>\n</tool_call>";
        let (_, calls) = parse_text_tools(&format!("{ghost}{CLOCK}"), Some(auto)).unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "get_time");
    }
}
