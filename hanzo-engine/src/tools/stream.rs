//! Incremental streaming state machine for separating answer content and parallel tool calls.
//!
//! Reasoning separation (`<think>...</think>`, Gemma channel tags, Harmony) happens upstream
//! in `ReasoningParser`. This state machine operates strictly on the post-reasoning answer
//! channel so that:
//! - Reasoning text mentioning `<tool_call>` never triggers tool buffering or early stop.
//! - Parallel tool calls (`parallel_tool_calls: true` / default) stream all emitted calls with
//!   monotonically increasing `index` (`0, 1, ...`) and distinct IDs without stopping after
//!   the first `</tool_call>`.
//! - Single-call mode (`parallel_tool_calls: false`) stops as soon as the first valid call
//!   completes.
//! - Inter-call whitespace and post-`</think>` leading whitespace before tool calls are not
//!   emitted as spurious `delta.content`, preserving streaming vs non-streaming parity.

use super::{parsers, ToolCallResponse, ToolCallingMatcher};

/// One step emitted by [`ToolStreamState::push`].
#[derive(Debug, Default)]
pub struct ToolStreamStep {
    /// Non-tool answer text ready to emit in `delta.content`.
    pub content: Option<String>,
    /// Newly completed tool calls with monotonic per-sequence indices.
    pub tool_calls: Vec<ToolCallResponse>,
    /// True only when `parallel_tool_calls == false` and the first valid call completed.
    pub stop_early: bool,
}

/// Per-sequence streaming tool/content separation state.
#[derive(Debug, Default)]
pub struct ToolStreamState {
    pending: String,
    next_call_index: usize,
    emitted_tool_calls: bool,
    emitted_content: bool,
}

impl ToolStreamState {
    pub fn new() -> Self {
        Self::default()
    }

    /// Whether at least one tool call has already been emitted on this stream.
    pub fn emitted_tool_calls(&self) -> bool {
        self.emitted_tool_calls
    }

    /// Number of tool calls emitted so far (also the next assigned `index`).
    pub fn next_call_index(&self) -> usize {
        self.next_call_index
    }

    /// Current buffered answer text (used for mid-stream tool grammar activation).
    pub fn pending(&self) -> &str {
        &self.pending
    }

    /// Feeds incremental post-reasoning answer text and emits any safe content delta and/or
    /// newly completed tool calls.
    pub fn push(
        &mut self,
        answer_delta: Option<&str>,
        is_final: bool,
        matcher: &ToolCallingMatcher,
    ) -> anyhow::Result<ToolStreamStep> {
        if let Some(delta) = answer_delta {
            self.pending.push_str(delta);
        }

        if matcher.is_none_choice() {
            let content = (!self.pending.is_empty()).then(|| {
                self.emitted_content = true;
                std::mem::take(&mut self.pending)
            });
            return Ok(ToolStreamStep {
                content,
                tool_calls: Vec::new(),
                stop_early: false,
            });
        }

        // Gemma 4's parser accepts a call even without its closing `<tool_call|>` tag (for
        // EOS tolerance). Mid-stream, wait for `<tool_call|>` so the closing tag itself never
        // leaks into `delta.content` on the next token.
        if !is_final
            && self.pending.contains("<|tool_call>")
            && !self.pending.contains("<tool_call|>")
        {
            return Ok(ToolStreamStep::default());
        }

        // First try to extract any complete tool call(s) in the pending answer buffer.
        let mut calls = matcher.get_call(&self.pending)?;
        if !calls.is_empty() {
            let stop_early = !matcher.parallel_tool_calls();
            if stop_early {
                calls.truncate(1);
            }
            for call in &mut calls {
                call.index = self.next_call_index;
                self.next_call_index += 1;
            }
            self.emitted_tool_calls = true;

            let outside = parsers::outside_calls(&self.pending, matcher.tools())?;
            if is_final || stop_early {
                self.pending.clear();
                let trimmed = outside.trim();
                let content = (!trimmed.is_empty()).then(|| {
                    self.emitted_content = true;
                    trimmed.to_string()
                });
                return Ok(ToolStreamStep {
                    content,
                    tool_calls: calls,
                    stop_early,
                });
            }

            // Keep any trailing partial/unclosed opener in `self.pending` for subsequent calls.
            let (safe_prefix, tail) = match parsers::find_opener_or_partial_suffix(&outside) {
                Some(split_pos) => (&outside[..split_pos], &outside[split_pos..]),
                None => (outside.as_str(), ""),
            };
            let content = if safe_prefix.trim().is_empty() {
                None
            } else {
                let emit = if self.emitted_content {
                    safe_prefix.to_string()
                } else {
                    safe_prefix.trim().to_string()
                };
                self.emitted_content = true;
                Some(emit)
            };
            self.pending = tail.to_string();
            return Ok(ToolStreamStep {
                content,
                tool_calls: calls,
                stop_early: false,
            });
        }

        // No complete tool calls parsed yet.
        if is_final {
            let pending = std::mem::take(&mut self.pending);
            if pending.is_empty() || (self.emitted_tool_calls && pending.trim().is_empty()) {
                return Ok(ToolStreamStep::default());
            }
            let content = if self.emitted_content {
                pending
            } else {
                self.emitted_content = true;
                pending
            };
            return Ok(ToolStreamStep {
                content: Some(content),
                tool_calls: Vec::new(),
                stop_early: false,
            });
        }

        if self.pending.is_empty() {
            return Ok(ToolStreamStep::default());
        }

        // Hold pure whitespace while waiting for the first non-whitespace token (e.g. `\n\n`
        // emitted right after `</think>` before `<tool_call>`) or between parallel tool calls.
        if self.pending.trim().is_empty() && (!self.emitted_content || self.emitted_tool_calls) {
            return Ok(ToolStreamStep::default());
        }

        // Hold raw JSON prefix when it could still complete as a bare JSON tool call.
        if matcher.could_be_raw_json_tool_prefix(&self.pending) {
            return Ok(ToolStreamStep::default());
        }

        // If a complete or partial tool-call opener starts inside `self.pending`, emit any
        // non-empty safe prefix before it and keep the opener tail buffered.
        if let Some(split_pos) = parsers::find_opener_or_partial_suffix(&self.pending) {
            if split_pos == 0 {
                return Ok(ToolStreamStep::default());
            }
            let prefix = &self.pending[..split_pos];
            if !self.emitted_content && prefix.trim().is_empty() {
                // Drop pure leading whitespace before an opener; keep the opener.
                self.pending = self.pending[split_pos..].to_string();
                return Ok(ToolStreamStep::default());
            }
            let emit = prefix.to_string();
            self.pending = self.pending[split_pos..].to_string();
            self.emitted_content = true;
            return Ok(ToolStreamStep {
                content: Some(emit),
                tool_calls: Vec::new(),
                stop_early: false,
            });
        }

        // Plain answer text with no tool-call opener.
        let emit = std::mem::take(&mut self.pending);
        self.emitted_content = true;
        Ok(ToolStreamStep {
            content: Some(emit),
            tool_calls: Vec::new(),
            stop_early: false,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;
    use std::sync::Arc;

    use hanzo_llm_mcp::{Function, Tool, ToolType};
    use serde_json::{json, Value};

    use super::*;
    use crate::reasoning_parsers::TagReasoningContext;
    use crate::tools::{parse_text_tools, ToolChoice};

    fn quote_and_fx_tools() -> Vec<Tool> {
        vec![
            Tool {
                tp: ToolType::Function,
                function: Function {
                    name: "get_quote".to_string(),
                    description: Some("Get stock price quote".to_string()),
                    parameters: Some(
                        serde_json::from_value(json!({
                            "type": "object",
                            "properties": { "symbol": { "type": "string" } },
                            "required": ["symbol"]
                        }))
                        .unwrap(),
                    ),
                    strict: None,
                },
            },
            Tool {
                tp: ToolType::Function,
                function: Function {
                    name: "get_fx_rate".to_string(),
                    description: Some("Get FX exchange rate".to_string()),
                    parameters: Some(
                        serde_json::from_value(json!({
                            "type": "object",
                            "properties": {
                                "base": { "type": "string" },
                                "quote": { "type": "string" }
                            },
                            "required": ["base", "quote"]
                        }))
                        .unwrap(),
                    ),
                    strict: None,
                },
            },
        ]
    }

    fn run_stream_chunks(
        chunks: &[&str],
        matcher: &ToolCallingMatcher,
        mut reasoning: Option<TagReasoningContext>,
    ) -> (Option<String>, Option<String>, Vec<ToolCallResponse>, bool) {
        let mut state = ToolStreamState::new();
        let mut content_acc = String::new();
        let mut reasoning_acc = String::new();
        let mut calls_acc = Vec::new();
        let mut stopped_early = false;

        for &chunk in chunks {
            let answer_delta = if let Some(ref mut rp) = reasoning {
                rp.process_bytes(chunk.as_bytes());
                if let Some(rd) = rp.get_reasoning_delta() {
                    reasoning_acc.push_str(&rd);
                }
                rp.get_content_delta()
            } else {
                Some(chunk.to_string())
            };

            let step = state
                .push(answer_delta.as_deref(), false, matcher)
                .expect("stream step");
            if let Some(c) = step.content {
                content_acc.push_str(&c);
            }
            calls_acc.extend(step.tool_calls);
            if step.stop_early {
                stopped_early = true;
                break;
            }
        }

        if !stopped_early {
            let final_answer = if let Some(ref mut rp) = reasoning {
                rp.finalize();
                if let Some(rd) = rp.get_reasoning_delta() {
                    reasoning_acc.push_str(&rd);
                }
                rp.get_content_delta()
            } else {
                None
            };
            let step = state
                .push(final_answer.as_deref(), true, matcher)
                .expect("final stream step");
            if let Some(c) = step.content {
                content_acc.push_str(&c);
            }
            calls_acc.extend(step.tool_calls);
        }

        (
            (!content_acc.is_empty()).then_some(content_acc),
            (!reasoning_acc.is_empty()).then_some(reasoning_acc),
            calls_acc,
            state.emitted_tool_calls(),
        )
    }

    #[test]
    fn zen7_qwen_xml_parallel_tool_calls_stream_vs_nonstream_parity() {
        let tools = quote_and_fx_tools();
        let matcher = Arc::new(
            ToolCallingMatcher::new(ToolChoice::Auto, Some(&tools))
                .unwrap()
                .with_xml_calls(true)
                .with_parallel_tool_calls(true),
        );

        // Prompt ended with `<think>`, model thinks, closes `</think>`, then emits 2 XML calls
        // split across small token chunks (including split `<tool_call>` delimiter).
        let chunks = [
            "Need ",
            "AAPL and USD/EUR.",
            "</thi",
            "nk>",
            "\n\n",
            "<tool",
            "_call>\n",
            "<function=get_quote>\n",
            "<parameter=symbol>\nAAPL\n</parameter>\n",
            "</function>\n</tool_call>",
            "\n",
            "<tool_call>\n<function=get_fx_rate>\n",
            "<parameter=base>\nUSD\n</parameter>\n",
            "<parameter=quote>\nEUR\n</parameter>\n",
            "</function>\n</tool_call>",
        ];
        let full_raw: String = chunks.concat();

        // Streaming path
        let (s_content, s_reasoning, s_calls, emitted) = run_stream_chunks(
            &chunks,
            &matcher,
            Some(TagReasoningContext::new_in_think_block()),
        );
        assert!(emitted);

        // Non-streaming path
        let mut rp = TagReasoningContext::new_in_think_block();
        rp.process_bytes(full_raw.as_bytes());
        rp.finalize();
        let ns_reasoning = rp.reasoning_content();
        let ns_raw_content = rp.content().unwrap();
        let (ns_content, ns_calls) =
            parse_text_tools(&ns_raw_content, Some(matcher.clone())).unwrap();

        // Semantic parity
        assert_eq!(s_content, None);
        assert_eq!(ns_content, None);
        assert_eq!(s_reasoning, ns_reasoning);
        assert_eq!(s_reasoning.as_deref(), Some("Need AAPL and USD/EUR."));

        assert_eq!(s_calls.len(), 2);
        assert_eq!(ns_calls.len(), 2);

        // Distinct unique IDs and contiguous indices 0, 1
        let s_ids: HashSet<&str> = s_calls.iter().map(|c| c.id.as_str()).collect();
        let ns_ids: HashSet<&str> = ns_calls.iter().map(|c| c.id.as_str()).collect();
        assert_eq!(s_ids.len(), 2, "streaming tool call IDs must be unique");
        assert_eq!(
            ns_ids.len(),
            2,
            "non-streaming tool call IDs must be unique"
        );
        assert!(s_calls.iter().all(|c| c.id.starts_with("call-")));

        for i in 0..2 {
            assert_eq!(s_calls[i].index, i);
            assert_eq!(ns_calls[i].index, i);
            assert_eq!(s_calls[i].function.name, ns_calls[i].function.name);
            let s_args: Value = serde_json::from_str(&s_calls[i].function.arguments).unwrap();
            let ns_args: Value = serde_json::from_str(&ns_calls[i].function.arguments).unwrap();
            assert_eq!(s_args, ns_args);
        }
        assert_eq!(s_calls[0].function.name, "get_quote");
        assert_eq!(
            serde_json::from_str::<Value>(&s_calls[0].function.arguments).unwrap(),
            json!({"symbol": "AAPL"})
        );
        assert_eq!(s_calls[1].function.name, "get_fx_rate");
        assert_eq!(
            serde_json::from_str::<Value>(&s_calls[1].function.arguments).unwrap(),
            json!({"base": "USD", "quote": "EUR"})
        );
    }

    #[test]
    fn zen7_qwen_json_three_parallel_calls_and_grammar_reactivation() {
        let tools = quote_and_fx_tools();
        let matcher = ToolCallingMatcher::new(ToolChoice::Auto, Some(&tools))
            .unwrap()
            .with_xml_calls(false)
            .with_parallel_tool_calls(true);

        // Verify mid-stream grammar activates on open call 1, does NOT spuriously activate
        // after call 1 closes, and DOES re-activate on open call 2.
        assert!(matcher.build_tool_call_grammar("<tool_call>").is_some());
        let after_first =
            r#"<tool_call>{"name":"get_quote","arguments":{"symbol":"AAPL"}}</tool_call>"#;
        assert!(
            matcher
                .build_tool_call_grammar(&format!("{after_first}\n"))
                .is_none(),
            "closed first call must not re-trigger tool grammar before second opener"
        );
        assert!(
            matcher
                .build_tool_call_grammar(&format!("{after_first}\n<tool_call>"))
                .is_some(),
            "second unclosed opener must re-trigger tool grammar"
        );

        let chunks = [
            r#"<tool_call>{"name":"get_quote","arguments":{"symbol":"AAPL"}}</tool_call>"#,
            "\n",
            r#"<tool_call>{"name":"get_fx_rate","arguments":{"base":"USD","quote":"EUR"}}</tool_call>"#,
            "\n",
            r#"<tool_call>{"name":"get_quote","arguments":{"symbol":"MSFT"}}</tool_call>"#,
        ];
        let (content, _, calls, emitted) = run_stream_chunks(&chunks, &matcher, None);
        assert!(emitted);
        assert_eq!(content, None);
        assert_eq!(calls.len(), 3);
        let ids: HashSet<&str> = calls.iter().map(|c| c.id.as_str()).collect();
        assert_eq!(ids.len(), 3);
        assert_eq!(calls[0].index, 0);
        assert_eq!(calls[1].index, 1);
        assert_eq!(calls[2].index, 2);
        assert_eq!(calls[2].function.arguments, r#"{"symbol":"MSFT"}"#);
    }

    #[test]
    fn parallel_tool_calls_false_stops_after_first_call() {
        let tools = quote_and_fx_tools();
        let matcher = ToolCallingMatcher::new(ToolChoice::Auto, Some(&tools))
            .unwrap()
            .with_xml_calls(true)
            .with_parallel_tool_calls(false);

        let chunks = [
            "<tool_call>\n<function=get_quote>\n<parameter=symbol>\nAAPL\n</parameter>\n</function>\n</tool_call>",
            "\n<tool_call>\n<function=get_fx_rate>\n<parameter=base>\nUSD\n</parameter>\n<parameter=quote>\nEUR\n</parameter>\n</function>\n</tool_call>",
        ];
        let (content, _, calls, emitted) = run_stream_chunks(&chunks, &matcher, None);
        assert!(emitted);
        assert_eq!(content, None);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].index, 0);
        assert_eq!(calls[0].function.name, "get_quote");
    }

    #[test]
    fn tool_call_inside_think_block_is_ignored_and_unclosed_think_stays_reasoning() {
        let tools = quote_and_fx_tools();
        let matcher = ToolCallingMatcher::new(ToolChoice::Auto, Some(&tools))
            .unwrap()
            .with_xml_calls(true);

        // Mentioning <tool_call> inside <think> must never produce a tool call or stop early.
        let chunks = [
            "Maybe call <tool_call>\n<function=get_quote>\n<parameter=symbol>\nBAD\n</parameter>\n</function>\n</tool_call>.",
            "</think>\n\n",
            "<tool_call>\n<function=get_quote>\n<parameter=symbol>\nAAPL\n</parameter>\n</function>\n</tool_call>",
            "\n<tool_call>\n<function=get_fx_rate>\n<parameter=base>\nUSD\n</parameter>\n<parameter=quote>\nJPY\n</parameter>\n</function>\n</tool_call>",
        ];
        let (content, reasoning, calls, emitted) = run_stream_chunks(
            &chunks,
            &matcher,
            Some(TagReasoningContext::new_in_think_block()),
        );
        assert!(emitted);
        assert_eq!(content, None);
        assert!(reasoning.unwrap().contains("BAD"));
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].function.arguments, r#"{"symbol":"AAPL"}"#);
        assert_eq!(
            serde_json::from_str::<Value>(&calls[1].function.arguments).unwrap(),
            json!({"base": "USD", "quote": "JPY"})
        );

        // Unclosed <think> at EOS stays strictly in reasoning_content; NEVER copied to content!
        let (unclosed_content, unclosed_reasoning, unclosed_calls, unclosed_emitted) =
            run_stream_chunks(
                &[r#"{"symbol":"AAPL","price":225.5,"stance":"bull"}"#],
                &matcher,
                Some(TagReasoningContext::new_in_think_block()),
            );
        assert!(!unclosed_emitted);
        assert_eq!(unclosed_content, None);
        assert!(unclosed_calls.is_empty());
        assert_eq!(
            unclosed_reasoning.as_deref(),
            Some(r#"{"symbol":"AAPL","price":225.5,"stance":"bull"}"#)
        );
    }

    #[test]
    fn plain_text_with_angle_brackets_and_preamble_before_parallel_calls() {
        let tools = quote_and_fx_tools();
        let matcher = ToolCallingMatcher::new(ToolChoice::Auto, Some(&tools))
            .unwrap()
            .with_xml_calls(true);

        let (text, _, calls, emitted) =
            run_stream_chunks(&["1 ", "<", " 2 and ", "<div", ">ok</div>"], &matcher, None);
        assert!(!emitted);
        assert!(calls.is_empty());
        assert_eq!(text.as_deref(), Some("1 < 2 and <div>ok</div>"));

        let (preamble, _, calls, emitted) = run_stream_chunks(
            &[
                "Checking both.\n",
                "<tool_call>\n<function=get_quote>\n<parameter=symbol>\nAAPL\n</parameter>\n</function>\n</tool_call>",
                "\n<tool_call>\n<function=get_fx_rate>\n<parameter=base>\nUSD\n</parameter>\n<parameter=quote>\nEUR\n</parameter>\n</function>\n</tool_call>",
            ],
            &matcher,
            None,
        );
        assert!(emitted);
        assert_eq!(preamble.as_deref().map(str::trim), Some("Checking both."));
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].index, 0);
        assert_eq!(calls[1].index, 1);
    }

    #[test]
    fn malformed_sibling_and_hallucinated_tool_calls_preserve_valid_calls_with_contiguous_indices()
    {
        let tools = quote_and_fx_tools();
        let matcher = ToolCallingMatcher::new(ToolChoice::Auto, Some(&tools)).unwrap();

        // Hallucinated first call + valid second call -> re-indexed to 0
        let msg = r#"<tool_call>{"name":"nonexistent","arguments":{}}</tool_call>
<tool_call>{"name":"get_fx_rate","arguments":{"base":"USD","quote":"EUR"}}</tool_call>"#;
        let calls = matcher.get_call(msg).unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].index, 0);
        assert_eq!(calls[0].function.name, "get_fx_rate");

        // Valid first call + malformed second block -> valid first call still survives
        let mixed = r#"<tool_call>{"name":"get_quote","arguments":{"symbol":"AAPL"}}</tool_call>
<tool_call>{"name":"get_fx_rate","arguments":"{broken"}</tool_call>"#;
        let calls = matcher.get_call(mixed).unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].index, 0);
        assert_eq!(calls[0].function.name, "get_quote");

        // Mistral Nemo multi-call array
        let nemo = r#"[TOOL_CALLS][{"name":"get_quote","arguments":{"symbol":"AAPL"}},{"name":"get_fx_rate","arguments":{"base":"USD","quote":"EUR"}}]"#;
        let calls = matcher.get_call(nemo).unwrap();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].index, 0);
        assert_eq!(calls[1].index, 1);
    }

    #[test]
    fn gemma4_stream_does_not_leak_closing_tag() {
        let tools = quote_and_fx_tools();
        let matcher = ToolCallingMatcher::new(ToolChoice::Auto, Some(&tools)).unwrap();

        let chunks = [
            r#"<|tool_call>call:get_quote{symbol:<|"|>AAPL<|"|>}"#,
            "<tool_call|>",
        ];
        let (content, _, calls, emitted) = run_stream_chunks(&chunks, &matcher, None);
        assert!(emitted);
        assert_eq!(content, None);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "get_quote");
    }

    #[test]
    fn zen7_back_to_back_zero_whitespace_parallel_xml_tool_calls() {
        // Exact raw token shape observed from live Zen 7 replay (`task-205`):
        // `</tool_call><tool_call>` with zero whitespace between blocks, even when split
        // across chunks or delivered in one chunk.
        let tools = quote_and_fx_tools();
        let matcher = Arc::new(
            ToolCallingMatcher::new(ToolChoice::Auto, Some(&tools))
                .unwrap()
                .with_xml_calls(true)
                .with_parallel_tool_calls(true),
        );
        let chunks = [
            "<tool_call>\n<function=get_quote>\n<parameter=symbol>\nAAPL\n</parameter>\n</function>\n</tool_call><tool_call>\n<function=get_fx_rate>\n",
            "<parameter=base>\nUSD\n</parameter>\n<parameter=quote>\nEUR\n</parameter>\n</function>\n</tool_call>",
        ];
        let (s_content, _, s_calls, emitted) = run_stream_chunks(&chunks, &matcher, None);
        assert!(emitted);
        assert_eq!(s_content, None);
        assert_eq!(s_calls.len(), 2);
        assert_eq!(s_calls[0].index, 0);
        assert_eq!(s_calls[1].index, 1);
        assert_ne!(s_calls[0].id, s_calls[1].id);
        assert_eq!(s_calls[0].function.name, "get_quote");
        assert_eq!(s_calls[0].function.arguments, r#"{"symbol":"AAPL"}"#);
        assert_eq!(s_calls[1].function.name, "get_fx_rate");
        assert_eq!(
            serde_json::from_str::<Value>(&s_calls[1].function.arguments).unwrap(),
            json!({"base": "USD", "quote": "EUR"})
        );

        let full = chunks.concat();
        let (ns_content, ns_calls) = parse_text_tools(&full, Some(matcher)).unwrap();
        assert_eq!(ns_content, None);
        assert_eq!(ns_calls.len(), 2);
        assert_eq!(ns_calls[0].function.name, s_calls[0].function.name);
        assert_eq!(ns_calls[1].function.name, s_calls[1].function.name);
    }
}
