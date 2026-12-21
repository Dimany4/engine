use std::sync::Arc;

use hanzo_ml::{DType, Result, Tensor};
use rand_isaac::Isaac64Rng;

use crate::{
    pipeline::ForwardInputsResult,
    prefix_cacher::PrefixCacheManagerV2,
    sampler::Logprobs,
    sequence::{Sequence, SequenceRecognizer, SequenceState, StopReason},
    tools::{parse_text_tools, ToolCallResponse, ToolCallType},
};
use hanzo_llm_mcp::CalledFunction;

use super::Pipeline;

macro_rules! fixup_sentencepiece {
    ($txt:expr) => {
        $txt.to_string().replace("▁", " ")
    };
    (Option $txt:expr) => {
        match &$txt {
            Some(txt) => Some(fixup_sentencepiece!(txt)),
            None => None,
        }
    };
}

fn parse_text_and_tool_calls(
    raw_text: &str,
    matcher: Option<Arc<crate::tools::ToolCallingMatcher>>,
) -> Result<(Option<String>, Vec<ToolCallResponse>)> {
    parse_text_tools(raw_text, matcher).map_err(hanzo_ml::Error::msg)
}

/// One streamed delta's content and tool calls. Calls are read from the answer only: with a
/// reasoning parser, from its content delta, never the raw text, which holds the think block too.
#[cfg(test)]
fn parse_streaming_text_and_tool_calls(
    content_delta: Option<String>,
    raw_delta: &str,
    has_reasoning_parser: bool,
    matcher: Option<Arc<crate::tools::ToolCallingMatcher>>,
) -> Result<(Option<String>, Vec<ToolCallResponse>)> {
    let raw_text = match content_delta {
        Some(content_delta) => content_delta,
        None if has_reasoning_parser => return Ok((None, Vec::new())),
        None => raw_delta.to_string(),
    };
    parse_text_and_tool_calls(raw_text.as_str(), matcher)
}

fn status_for_stop_reason(
    reason: crate::sequence::StopReason,
) -> crate::engine::ledger::TerminalStatus {
    if matches!(reason, crate::sequence::StopReason::Canceled) {
        crate::engine::ledger::TerminalStatus::Canceled
    } else {
        crate::engine::ledger::TerminalStatus::Completed
    }
}

/// Reads usage + execution trace under one `SequenceGroup` lock, releases the lock before
/// entering the ledger, and records the terminal request event once (`serve_api:` + `serve_trace:`).
#[cfg(test)]
fn record_group_finish(
    drafter: Option<crate::speculative::SpeculativeAttachInfo>,
    seq: &Sequence,
    clear_group_totals: bool,
) -> crate::Usage {
    record_group_finish_with_status(
        drafter,
        seq,
        clear_group_totals,
        crate::engine::ledger::TerminalStatus::Completed,
    )
}

fn record_group_finish_with_status(
    drafter: Option<crate::speculative::SpeculativeAttachInfo>,
    seq: &Sequence,
    clear_group_totals: bool,
    status: crate::engine::ledger::TerminalStatus,
) -> crate::Usage {
    let (should_log, usage, trace) = {
        let mut group = seq.get_mut_group();
        let should_log = !std::mem::replace(&mut group.trace_logged, true);
        let usage = group.get_usage();
        if clear_group_totals {
            group.total_prompt_toks = 0;
            group.total_toks = 0;
        }
        (should_log, usage, group.execution_trace.clone())
    };
    if should_log {
        let structured = matches!(seq.recognizer, SequenceRecognizer::Llguidance(_))
            && !seq.is_tool_grammar_active();
        crate::engine::ledger::record_with_trace(
            &usage,
            drafter.as_ref().map(|d| d.name()),
            structured,
            &trace,
            *seq.id(),
            status,
        );
    }
    usage
}

pub(crate) async fn finish_or_add_toks_to_seq(
    this: &dyn Pipeline,
    prefix_cacher: &mut PrefixCacheManagerV2,
    seq: &mut Sequence,
    logprobs: Logprobs,
    eos_tok: Option<&[u32]>,
    use_prefix_cacher: bool,
) -> Result<()> {
    // Record prefill wall-time once, at the first sampled token and before any
    // detokenization or response construction below. `step_start_instant` is set
    // just before the prompt forward; sampling has already forced that forward's
    // device sync, so this elapsed span is the true prompt-forward -> first-token
    // latency -- identical for single-token (max_len=1 / prompt benchmarks, which
    // finish inside the prompt step) and multi-token requests, on every backend.
    // Recording it here (not after step() returns) keeps post-forward overhead
    // out of the number so avg_prompt_tok_per_sec reflects real prefill throughput.
    if seq.total_prompt_time.is_none() {
        if let Some(start) = seq.step_start_instant {
            seq.total_prompt_time = Some(start.elapsed().as_millis());
        }
    }

    let metadata = this.get_metadata();
    let max_model_len = if metadata.qsa_unlimited_window_active() {
        usize::MAX
    } else {
        metadata.max_seq_len
    };
    let mut is_done = seq.is_done(logprobs.token, eos_tok, max_model_len);
    let tok_env = metadata.tok_env().ok_or(hanzo_ml::Error::Msg(
        "`finish_or_add_toks_to_seq` requires the pipeline to have a token trie".to_string(),
    ))?;
    // Belt-and-suspenders: if a request grammar (not a mid-stream tool grammar) reached its
    // stop state by consuming its own EOS token, terminate as EOS before appending that token.
    if is_done.is_none()
        && !seq.is_tool_grammar_active()
        && matches!(&seq.recognizer, SequenceRecognizer::Llguidance(llg) if llg.is_stopped())
        && logprobs.token == tok_env.tok_trie().eos_token()
    {
        seq.set_state(SequenceState::Done(StopReason::Eos));
        is_done = Some(StopReason::Eos);
    }
    // Include special tokens when tool calling is active (so tool parsers can see
    // delimiters like <tool_call>, [TOOL_CALLS], <|python_tag|>) or when think tag
    // mode is enabled (so <think>/<\/think> delimiters are visible in the output).
    let include_special = seq.tools.is_some() || seq.needs_special_tokens();
    let completion_bytes = tok_env
        .tok_trie()
        .decode_ext(&[logprobs.token], include_special);
    if let Some(stop) = seq.add_token(logprobs.clone(), completion_bytes, &is_done) {
        is_done = Some(stop);
    }

    // If we can have a tool and a post-reasoning tool call ends the turn, stop early.
    // Skip while still inside `<think>` so thinking text mentioning `<tool_call>` cannot
    // terminate generation mid-reasoning; streaming handles tool-call turn boundaries via
    // `ToolStreamState`.
    if !seq.get_mut_group().is_streaming && is_done.is_none() && !seq.in_reasoning() {
        if let Some(ref t) = seq.tools {
            let answer_text = if seq.reasoning_mode().is_some() {
                seq.get_response_content()
            } else {
                seq.peek_delta().ok().flatten()
            };
            if let Some(ref d) = answer_text {
                let (_tool_use_still_possible, tool_use_is_done) =
                    t.prefix_could_be_tool(d.as_str())?;

                if tool_use_is_done
                    && t.call_ends_turn(d)
                    && parse_text_tools(d, seq.tools.clone())
                        .is_ok_and(|(_, calls)| !calls.is_empty())
                {
                    seq.set_state(SequenceState::Done(StopReason::Eos));
                    seq.release_held();
                    is_done = Some(StopReason::Eos);
                }
            }
        }
    }

    // Mid-stream grammar activation for tool calls.
    // When an unclosed tool call prefix is detected in the post-reasoning answer channel
    // and no grammar is already active, build a format-specific grammar and activate it so
    // subsequent tokens are constrained to valid tool call syntax.
    // For Harmony mode, tool calls are signaled by token-level markers (not
    // text prefixes), so we also check HarmonyContext for new tool calls.
    //
    // Skip when the sequence is already done or still inside a `<think>` reasoning block.
    if matches!(seq.recognizer, SequenceRecognizer::None)
        && is_done.is_none()
        && !seq.in_reasoning()
    {
        // Try text-based detection on the post-reasoning answer first, then Harmony token detection.
        let grm = if let Some(ref t) = seq.tools {
            let answer_text = if seq.reasoning_mode().is_some() {
                seq.get_response_content()
            } else {
                Some(String::from_utf8_lossy(seq.completion_bytes()).into_owned())
            };
            answer_text.and_then(|text| t.build_tool_call_grammar(text.as_str()))
        } else {
            None
        };
        let grm = grm.or_else(|| {
            if seq.needs_harmony_tool_grammar() {
                let recipient = seq.harmony_current_tool_recipient();
                seq.tools
                    .as_ref()?
                    .build_harmony_tool_grammar(recipient.as_deref())
            } else {
                None
            }
        });

        if let Some(grm) = grm {
            if let Some(ref factory) = metadata.llg_factory {
                match crate::pipeline::llg::constraint_from_llg_grammar(factory, grm) {
                    Ok(matcher) => {
                        tracing::debug!("Activated tool call grammar");
                        seq.recognizer = SequenceRecognizer::Llguidance(Box::new(matcher));
                        seq.set_tool_grammar_active(true);
                    }
                    Err(e) => {
                        tracing::warn!(
                            "Failed to build tool call grammar: {e}. \
                             Continuing without constraint."
                        );
                    }
                }
            }
        }
    }

    // Handle streaming requests
    if seq.get_mut_group().is_streaming {
        if is_done.is_some() && seq.reasoning_mode().is_some() {
            seq.finalize_reasoning();
        }
        let delta_result = seq.get_delta();
        let delta_opt = crate::handle_seq_error_stateaware_ok!(delta_result, seq);
        if delta_opt.is_some() || is_done.is_some() {
            let delta = delta_opt.unwrap_or_default();
            let mut should_send_chunk = true;
            if seq.get_mut_group().is_chat {
                let (content_delta, reasoning_delta, tool_calls) = if seq.is_harmony_mode() {
                    let content_delta = seq.get_response_content_delta();
                    let reasoning_delta = seq.get_reasoning_content_delta();
                    // In Harmony mode, only finalize tool calls when the sequence is done
                    // (EOS token or stop string), not when we first detect a tool call.
                    // This ensures tool call arguments are fully generated.
                    let tool_calls = if is_done.is_some() && seq.has_harmony_tool_calls() {
                        // Sequence is done and has tool calls - finalize and send them
                        is_done = Some(StopReason::ToolCalls);
                        let harmony_tool_calls = seq.get_harmony_tool_calls();
                        harmony_tool_calls
                            .into_iter()
                            .enumerate()
                            .map(|(i, tc)| ToolCallResponse {
                                index: i,
                                id: tc.id,
                                tp: ToolCallType::Function,
                                function: CalledFunction {
                                    name: tc.name,
                                    arguments: tc.arguments,
                                },
                            })
                            .collect()
                    } else {
                        vec![]
                    };
                    (content_delta, reasoning_delta, tool_calls)
                } else {
                    let reasoning_delta = seq.get_reasoning_content_delta();
                    let answer_delta = if seq.reasoning_mode().is_some() {
                        seq.get_response_content_delta()
                    } else if !delta.is_empty() {
                        Some(delta.clone())
                    } else {
                        None
                    };

                    if let Some(matcher) = seq.tools.clone() {
                        let step = seq
                            .tool_stream_mut()
                            .push(answer_delta.as_deref(), is_done.is_some(), &matcher)
                            .map_err(hanzo_ml::Error::msg)?;
                        seq.streamed_calls = seq.tool_stream().next_call_index();
                        let ended =
                            matches!(is_done, Some(StopReason::Eos | StopReason::StopTok(_)));
                        if step.stop_early {
                            seq.set_state(SequenceState::Done(StopReason::ToolCalls));
                            seq.release_held();
                            is_done = Some(StopReason::ToolCalls);
                        } else if seq.streamed_calls > 0 && ended {
                            is_done = Some(StopReason::ToolCalls);
                        }
                        (step.content, reasoning_delta, step.tool_calls)
                    } else {
                        (
                            answer_delta.filter(|s| !s.is_empty()),
                            reasoning_delta,
                            Vec::new(),
                        )
                    }
                };

                let has_payload = content_delta.is_some()
                    || reasoning_delta.is_some()
                    || !tool_calls.is_empty()
                    || is_done.is_some();

                if has_payload {
                    seq.add_streaming_chunk_choice_to_group(crate::ChunkChoice {
                        delta: crate::Delta {
                            content: fixup_sentencepiece!(Option content_delta),
                            role: "assistant".to_string(),
                            tool_calls: Some(tool_calls).filter(|v| !v.is_empty()),
                            reasoning_content: reasoning_delta,
                        },
                        index: seq.get_response_index(),
                        finish_reason: is_done.map(|x| x.to_string()),
                        logprobs: if seq.return_logprobs() {
                            Some(crate::ResponseLogprob {
                                token: delta,
                                bytes: logprobs.bytes.clone().map(|b| b.into_bytes()),
                                logprob: logprobs.logprob,
                                top_logprobs: logprobs.top_logprobs.unwrap().clone(),
                            })
                        } else {
                            None
                        },
                    });
                } else {
                    should_send_chunk = false;
                }
            } else {
                seq.add_streaming_completion_chunk_choice_to_group(crate::CompletionChunkChoice {
                    text: fixup_sentencepiece!(delta),
                    index: seq.get_response_index(),
                    finish_reason: is_done.map(|x| x.to_string()),
                    logprobs: if seq.return_logprobs() {
                        Some(crate::CompletionLogprobs::new(
                            &[crate::ResponseLogprob {
                                token: delta,
                                bytes: logprobs.bytes.clone().map(|b| b.into_bytes()),
                                logprob: logprobs.logprob,
                                top_logprobs: logprobs.top_logprobs.unwrap().clone(),
                            }],
                            0,
                        ))
                    } else {
                        None
                    },
                });
            }

            if should_send_chunk {
                // Send usage on final chunk, recording terminal status after delivery check.
                let final_snapshot = if let Some(reason) = is_done {
                    seq.update_time_info();
                    let (should_log, usage, trace) = {
                        let mut group = seq.get_mut_group();
                        let should_log = !std::mem::replace(&mut group.trace_logged, true);
                        let usage = group.get_usage();
                        group.total_prompt_toks = 0;
                        group.total_toks = 0;
                        (should_log, usage, group.execution_trace.clone())
                    };
                    Some((reason, should_log, usage, trace))
                } else {
                    None
                };
                let usage_opt = final_snapshot.as_ref().map(|(_, _, u, _)| u.clone());

                let send_failed = seq
                    .get_mut_group()
                    .maybe_send_streaming_response(seq, this.name().clone(), usage_opt)
                    .await
                    .is_err();

                if let Some((reason, should_log, usage, trace)) = final_snapshot {
                    if should_log {
                        let status = if send_failed {
                            crate::engine::ledger::TerminalStatus::Canceled
                        } else {
                            status_for_stop_reason(reason)
                        };
                        let structured =
                            matches!(seq.recognizer, SequenceRecognizer::Llguidance(_))
                                && !seq.is_tool_grammar_active();
                        crate::engine::ledger::record_with_trace(
                            &usage,
                            this.drafter().as_ref().map(|d| d.name()),
                            structured,
                            &trace,
                            *seq.id(),
                            status,
                        );
                    }
                }

                if send_failed {
                    if is_done.is_none() {
                        seq.update_time_info();
                        record_group_finish_with_status(
                            this.drafter(),
                            seq,
                            true,
                            crate::engine::ledger::TerminalStatus::Canceled,
                        );
                    }
                    // If we can't send the response, cancel the sequence
                    seq.set_state(crate::sequence::SequenceState::Done(
                        crate::sequence::StopReason::Canceled,
                    ));
                    this.reset_non_granular_state();
                }
            }
        }

        // Handle Done state regardless of tool detection - must be outside the tool_use check
        // to ensure sequence completes even when tool detection thinks output might be a tool call
        if let Some(reason) = is_done {
            if use_prefix_cacher {
                let recurrent_snapshots = if this.cache().is_hybrid() {
                    seq.recurrent_state_idx()
                        .and_then(|idx| this.cache().hybrid().snapshot_recurrent_state(idx).ok())
                } else {
                    None
                };
                prefix_cacher.add_sequence(seq, recurrent_snapshots);
                prefix_cacher.evict_caches()?;
            }
            seq.set_state(crate::sequence::SequenceState::Done(reason));
            this.reset_non_granular_state();
        }
    } else if let Some(mut reason) = is_done {
        /*
        ***********************
        Finish the sequence now
        ***********************
        */
        {
            seq.set_state(crate::sequence::SequenceState::Done(reason));
            let (tokenizer, pipeline_name) = {
                let pipeline_name = this.name();
                let tokenizer = this.tokenizer();
                (tokenizer, pipeline_name)
            };

            let logprobs = if seq.return_logprobs() {
                let mut logprobs = Vec::new();
                for logprob in seq.logprobs() {
                    let resp_logprob = crate::ResponseLogprob {
                        token: crate::handle_seq_error_stateaware_ok!(
                        tokenizer
                        .as_ref()
                        .ok_or(hanzo_ml::Error::Msg(
                            "`finish_or_add_toks_to_seq` requires the pipeline to have a tokenizer"
                                .to_string(),
                        ))?.decode(&[logprob.token], false),
                        seq
                    ),
                        bytes: logprob.bytes.clone().map(|b| b.into_bytes()),
                        logprob: logprob.logprob,
                        top_logprobs: logprob.top_logprobs.clone().unwrap(),
                    };
                    logprobs.push(resp_logprob);
                }
                Some(logprobs)
            } else {
                None
            };

            // Signal EOS to all reasoning parsers
            seq.finalize_reasoning();

            // A stop string never enters the completion, so its text is the whole completion.
            let text = match reason {
                crate::sequence::StopReason::Length(_)
                | crate::sequence::StopReason::ModelLength(_)
                | crate::sequence::StopReason::Eos
                | crate::sequence::StopReason::StopTok(_)
                | crate::sequence::StopReason::Canceled
                | crate::sequence::StopReason::ToolCalls
                | crate::sequence::StopReason::StopString { .. } => {
                    String::from_utf8_lossy(seq.completion_bytes()).to_string()
                }
                crate::sequence::StopReason::GeneratedImage
                | crate::sequence::StopReason::GeneratedSpeech
                | crate::sequence::StopReason::GeneratedFrames
                | crate::sequence::StopReason::GeneratedTranscription => {
                    hanzo_ml::bail!("Stop reason was a non-text generation.")
                }
            };

            // A completion is the exact continuation of its prompt; a chat message drops the
            // whitespace the first token carries.
            let is_chat = seq.get_mut_group().is_chat;
            let text = if is_chat {
                text.trim_start().to_string()
            } else {
                text
            };
            let mut declined = false;
            if is_chat {
                let (text_new, tool_calls, reasoning_content) =
                    if let Some(mode) = seq.reasoning_mode() {
                        let final_content = seq.get_response_content();
                        let reasoning = seq.get_reasoning_content();

                        let (final_content, tool_calls) =
                            if mode == crate::reasoning_parsers::ReasoningMode::Harmony {
                                let harmony_tool_calls = seq.get_harmony_tool_calls();
                                let tool_calls = harmony_tool_calls
                                    .into_iter()
                                    .enumerate()
                                    .map(|(i, tc)| ToolCallResponse {
                                        index: i,
                                        id: tc.id,
                                        tp: ToolCallType::Function,
                                        function: CalledFunction {
                                            name: tc.name,
                                            arguments: tc.arguments,
                                        },
                                    })
                                    .collect();
                                (final_content, tool_calls)
                            } else if let Some(ref content) = final_content {
                                // A call's own text is not content.
                                parse_text_and_tool_calls(content.as_str(), seq.tools.clone())?
                            } else {
                                (None, vec![])
                            };

                        (final_content, tool_calls, reasoning)
                    } else {
                        let (text_new, tool_calls) =
                            parse_text_and_tool_calls(text.as_str(), seq.tools.clone())?;
                        (text_new, tool_calls, None)
                    };

                if !tool_calls.is_empty() {
                    reason = StopReason::ToolCalls;
                }
                // A request that had to call a tool and did not is refused,
                // not answered with text.
                declined = tool_calls.is_empty()
                    && seq.tools.as_ref().is_some_and(|tools| tools.must_call());

                let choice = crate::Choice {
                    finish_reason: fixup_sentencepiece!(reason),
                    index: seq.get_response_index(),
                    message: crate::ResponseMessage {
                        content: text_new,
                        role: "assistant".to_string(),
                        tool_calls: Some(tool_calls).filter(|v| !v.is_empty()),
                        reasoning_content,
                    },
                    logprobs: logprobs.map(|l| crate::Logprobs { content: Some(l) }),
                };
                seq.add_choice_to_group(choice);
            } else {
                let choice = crate::CompletionChoice {
                    finish_reason: fixup_sentencepiece!(reason),
                    index: seq.get_response_index(),
                    text,
                    logprobs: logprobs.map(|l| crate::CompletionLogprobs::new(&l, 0)),
                };
                seq.add_completion_choice_to_group(choice);
            }

            if use_prefix_cacher {
                let recurrent_snapshots = if this.cache().is_hybrid() {
                    seq.recurrent_state_idx()
                        .and_then(|idx| this.cache().hybrid().snapshot_recurrent_state(idx).ok())
                } else {
                    None
                };
                prefix_cacher.add_sequence(seq, recurrent_snapshots);
                prefix_cacher.evict_caches()?;
            }

            // Ensure timing info is synced to group before sending response
            seq.update_time_info();
            let non_stream_status = if declined {
                crate::engine::ledger::TerminalStatus::Error
            } else {
                status_for_stop_reason(reason)
            };
            record_group_finish_with_status(this.drafter(), seq, false, non_stream_status);

            let mut group = seq.get_mut_group();
            if group.is_chat {
                let response = crate::ChatCompletionResponse {
                    id: seq.id().to_string(),
                    choices: group.get_choices().to_vec(),
                    created: seq.creation_time(),
                    model: pipeline_name,
                    system_fingerprint: crate::SYSTEM_FINGERPRINT.to_string(),
                    object: "chat.completion".to_string(),
                    usage: group.get_usage(),
                    agentic_tool_calls: None,
                    files: None,
                    session_id: None,
                };
                if declined {
                    group
                        .send_chat_model_error(
                            crate::tools::FORCED_CALL_DECLINED.to_string(),
                            response,
                            seq.responder(),
                        )
                        .await
                        .map_err(hanzo_ml::Error::msg)?;
                } else {
                    group
                        .maybe_send_chat_done_response(response, seq.responder())
                        .await
                        .map_err(hanzo_ml::Error::msg)?;
                }
            } else {
                let completion_response = crate::CompletionResponse {
                    id: seq.id().to_string(),
                    choices: group.get_completion_choices(),
                    created: seq.creation_time(),
                    model: pipeline_name,
                    system_fingerprint: crate::SYSTEM_FINGERPRINT.to_string(),
                    object: "text_completion".to_string(),
                    usage: group.get_usage(),
                };
                group
                    .maybe_send_completion_done_response(completion_response, seq.responder())
                    .await
                    .map_err(hanzo_ml::Error::msg)?;
            }
        }
        this.reset_non_granular_state();
    }

    Ok(())
}

/// Extract vocabulary size if `logits` represents a single token row (`[V]`, `[1, V]`, or `[1, 1, V]`).
#[cfg(feature = "cuda")]
fn single_row_vocab(logits: &Tensor) -> Option<usize> {
    match logits.dims() {
        [v] | [1, v] | [1, 1, v] if *v > 0 => Some(*v),
        _ => None,
    }
}

/// Returns `true` when the entire batch can be sampled directly on CUDA without
/// moving `B x vocab` logits to host memory.
#[cfg(feature = "cuda")]
pub(crate) fn can_batch_sample_on_cuda(
    seqs: &[&mut Sequence],
    results: &[Option<ForwardInputsResult>],
) -> bool {
    if seqs.is_empty() || seqs.len() != results.len() {
        return false;
    }
    let mut expected_device: Option<hanzo_ml::Device> = None;
    let mut expected_dtype: Option<DType> = None;
    let mut expected_vocab: Option<usize> = None;
    let mut max_topk = 1usize;

    for (seq, res) in seqs.iter().zip(results.iter()) {
        let Some(ForwardInputsResult::CausalGeneration { logits }) = res else {
            return false;
        };
        if !logits.device().is_cuda() {
            return false;
        }
        let dtype = logits.dtype();
        if !matches!(dtype, DType::F32 | DType::BF16 | DType::F16) {
            return false;
        }
        let Some(vocab) = single_row_vocab(logits) else {
            return false;
        };
        if let Some(ref dev) = expected_device {
            if !logits.device().same_device(dev) {
                return false;
            }
        } else {
            expected_device = Some(logits.device().clone());
        }
        if let Some(dt) = expected_dtype {
            if dt != dtype {
                return false;
            }
        } else {
            expected_dtype = Some(dtype);
        }
        if let Some(v) = expected_vocab {
            if v != vocab {
                return false;
            }
        } else {
            expected_vocab = Some(vocab);
        }
        if seq.forced_token().is_some() {
            return false;
        }
        if matches!(seq.recognizer, SequenceRecognizer::Llguidance(_)) && seq.grammar_binds() {
            return false;
        }
        let sampler = seq.sampler();
        if !sampler.can_batch_sample_on_device(seq.return_logprobs()) {
            return false;
        }
        if !sampler.is_argmax() {
            max_topk = max_topk.max(sampler.top_k() as usize);
        }
    }

    if max_topk > 1 {
        let vocab = expected_vocab.unwrap_or(0);
        let nblocks = vocab.div_ceil(crate::ops::CUDA_BATCHED_TOPK_CHUNK_SIZE);
        if nblocks * max_topk.min(vocab) > crate::ops::CUDA_BATCHED_TOPK_MAX_STAGE2_CANDIDATES {
            return false;
        }
    }
    true
}

#[cfg(not(feature = "cuda"))]
pub(crate) fn can_batch_sample_on_cuda(
    _seqs: &[&mut Sequence],
    _results: &[Option<ForwardInputsResult>],
) -> bool {
    false
}

/// Attempt to sample an entire CUDA batch in one GPU kernel launch + one tiny D2H read.
#[cfg(feature = "cuda")]
fn try_sample_batch_on_cuda(
    seqs: &[&mut Sequence],
    logits_seq: &[Tensor],
    rng: &Arc<std::sync::Mutex<Isaac64Rng>>,
) -> Result<Option<Vec<Result<Logprobs>>>> {
    if seqs.is_empty() || seqs.len() != logits_seq.len() {
        return Ok(None);
    }
    let first_dev = logits_seq[0].device();
    let first_dtype = logits_seq[0].dtype();
    if !first_dev.is_cuda() || !matches!(first_dtype, DType::F32 | DType::BF16 | DType::F16) {
        return Ok(None);
    }
    let Some(vocab) = single_row_vocab(&logits_seq[0]) else {
        return Ok(None);
    };
    for (seq, logits) in seqs.iter().zip(logits_seq.iter()) {
        if !logits.device().same_device(first_dev)
            || logits.dtype() != first_dtype
            || single_row_vocab(logits) != Some(vocab)
            || seq.forced_token().is_some()
            || (matches!(seq.recognizer, SequenceRecognizer::Llguidance(_)) && seq.grammar_binds())
            || !seq
                .sampler()
                .can_batch_sample_on_device(seq.return_logprobs())
        {
            return Ok(None);
        }
    }

    let logits_2d = if logits_seq.len() == 1 {
        logits_seq[0].reshape((1, vocab))?
    } else {
        let rows: Vec<Tensor> = logits_seq
            .iter()
            .map(|t| t.reshape((1, vocab)))
            .collect::<Result<Vec<_>>>()?;
        Tensor::cat(&rows, 0)?
    };

    let sampler_arcs: Vec<Arc<crate::sampler::Sampler>> =
        seqs.iter().map(|s| s.sampler()).collect();
    let sampler_refs: Vec<&crate::sampler::Sampler> =
        sampler_arcs.iter().map(|s| s.as_ref()).collect();
    let rngs: Vec<Arc<std::sync::Mutex<Isaac64Rng>>> = seqs.iter().map(|s| s.rng(rng)).collect();

    let Some(sampled) =
        crate::sampler::Sampler::sample_batched_on_cuda(&sampler_refs, &logits_2d, &rngs)?
    else {
        return Ok(None);
    };
    Ok(Some(sampled.into_iter().map(Ok).collect()))
}

pub async fn sample_and_add_toks(
    this: &dyn Pipeline,
    seqs: &mut [&mut Sequence],
    logits_seq: Vec<Tensor>,
    prefix_cacher: &mut PrefixCacheManagerV2,
    disable_eos_stop: bool,
    rng: Arc<std::sync::Mutex<Isaac64Rng>>,
) -> Result<()> {
    let seqs_len = seqs.len();
    debug_assert_eq!(logits_seq.len(), seqs_len);

    let use_async_pool = seqs_len > 1;

    #[cfg(feature = "cuda")]
    let batched_cuda = try_sample_batch_on_cuda(seqs, &logits_seq, &rng)?;
    #[cfg(not(feature = "cuda"))]
    let batched_cuda: Option<Vec<Result<Logprobs>>> = None;

    let mut sampled_vec = if let Some(sampled) = batched_cuda {
        sampled
    } else {
        // If we stayed on CUDA for batched eligibility and fell back (e.g. non-finite logits),
        // move multi-sequence logits to CPU before dispatching to the rayon pool.
        let logits_seq = if seqs_len > 1 && logits_seq.iter().any(|l| l.device().is_cuda()) {
            logits_seq
                .into_iter()
                .map(|l| l.to_device(&hanzo_ml::Device::Cpu))
                .collect::<Result<Vec<_>>>()?
        } else {
            logits_seq
        };
        let sampling_futures: Vec<_> = std::iter::zip(logits_seq, seqs.iter_mut())
            .map(|(logits_per_seq, seq)| {
                let return_logprobs = seq.return_logprobs();
                sample_sequence(
                    logits_per_seq,
                    seq,
                    return_logprobs,
                    rng.clone(),
                    use_async_pool,
                    false,
                    use_async_pool,
                )
            })
            .collect();
        futures::future::join_all(sampling_futures).await
    };

    // Ring tensor-parallel: replace every rank's independently-sampled token with the head's, so a
    // near-tie argmax can't silently desync the lockstep KV caches. No-op unless ring TP is active.
    if hanzo_quant::distributed::use_ring() && !crate::pipeline_parallel::use_pipeline_parallel() {
        let mut token_ids: Vec<u32> = sampled_vec
            .iter()
            .map(|s| s.as_ref().map(|lp| lp.token).unwrap_or_default())
            .collect();
        hanzo_quant::distributed::broadcast_head_tokens(&mut token_ids)?;
        for (sampled, id) in sampled_vec.iter_mut().zip(token_ids) {
            if let Ok(lp) = sampled {
                lp.token = id;
            }
        }
    }

    for (sampled, seq) in std::iter::zip(sampled_vec, seqs.iter_mut()) {
        let next_token = crate::handle_seq_error_stateaware_ok!(sampled, seq);

        let metadata = this.get_metadata();
        let eos_tok = if disable_eos_stop {
            None
        } else {
            Some(&metadata.eos_tok[..])
        };

        finish_or_add_toks_to_seq(this, prefix_cacher, seq, next_token, eos_tok, true).await?;
    }

    Ok(())
}

/// Async sample optionally adding to trie. `rng` is the engine's shared RNG; a seeded sequence
/// draws from its own instead.
#[allow(clippy::too_many_arguments)]
pub async fn sample_sequence(
    logits: Tensor,
    seq: &mut Sequence,
    return_logprobs: bool,
    rng: Arc<std::sync::Mutex<Isaac64Rng>>,
    use_async_pool: bool,
    sample_speculative: bool,
    multiple_sequences: bool,
) -> Result<Logprobs> {
    let logits = logits.squeeze(0)?.squeeze(0)?.to_dtype(DType::F32)?;

    // The engine is closing the think block: its token, not the model's draw.
    if let Some(token) = seq.forced_token() {
        return seq.sampler().forced(&logits, token, return_logprobs);
    }

    let rng = seq.rng(&rng);
    let sampler = seq.sampler();
    let ctx_clone = seq.get_toks().to_vec();
    let rng_clone = rng.clone();
    let logits_clone = logits.clone();
    let first_lobprobs_response = if use_async_pool {
        tokio_rayon::spawn(move || {
            sampler.sample(
                logits_clone,
                &ctx_clone,
                return_logprobs,
                rng_clone,
                sample_speculative,
                multiple_sequences,
            )
        })
        .await?
    } else {
        sampler.sample(
            logits_clone,
            &ctx_clone,
            return_logprobs,
            rng_clone,
            sample_speculative,
            multiple_sequences,
        )?
    };

    // The request's grammar describes the answer: the think block is written free, and the
    // grammar starts at the token after its close.
    let answering = seq.grammar_binds();
    let bias_if_not_allowed = match &mut seq.recognizer {
        SequenceRecognizer::Llguidance(_) if !answering => None,
        SequenceRecognizer::Llguidance(ref mut llg) => {
            if !llg.is_stopped()
                && llg
                    .validate_tokens(&[first_lobprobs_response.token])
                    .unwrap_or(0)
                    == 1
            {
                None
            } else {
                let mask = llg.compute_mask_or_eos().map_err(hanzo_ml::Error::msg)?;
                if mask.is_allowed(first_lobprobs_response.token) {
                    // shouldn't really happen, except for EOS
                    None
                } else {
                    let mut acc = vec![-f32::INFINITY; logits.shape().dims1().unwrap()];
                    mask.iter_set_entries(|idx| {
                        if idx < acc.len() {
                            acc[idx] = 0.0;
                        }
                    });

                    Some(acc)
                }
            }
        }
        SequenceRecognizer::None => None,
    };
    let second_logprobs_response = match bias_if_not_allowed {
        Some(acc) => {
            let new_logits = (&logits + Tensor::from_slice(&acc, acc.len(), logits.device())?)?;

            let ctx_clone = seq.get_toks().to_vec();
            let rng_clone = rng.clone();
            let sampler = seq.sampler();
            if use_async_pool {
                tokio_rayon::spawn(move || {
                    sampler.sample(
                        new_logits,
                        &ctx_clone,
                        return_logprobs,
                        rng_clone,
                        sample_speculative,
                        multiple_sequences,
                    )
                })
                .await?
            } else {
                sampler.sample(
                    new_logits,
                    &ctx_clone,
                    return_logprobs,
                    rng_clone,
                    sample_speculative,
                    multiple_sequences,
                )?
            }
        }
        None => first_lobprobs_response,
    };

    match seq.recognizer {
        SequenceRecognizer::Llguidance(_) if !answering => {}
        SequenceRecognizer::Llguidance(ref mut llg) => {
            if !llg.is_stopped() {
                llg.consume_token(second_logprobs_response.token)
                    .map_err(hanzo_ml::Error::msg)?;
            }
        }
        SequenceRecognizer::None => {}
    }

    // Deactivate mid-stream tool grammar when the grammar has completed
    // (i.e. the full tool call body and closing delimiter have been
    // generated).  This allows re-activation for subsequent tool calls
    // in multi-tool-call turns.
    if let SequenceRecognizer::Llguidance(ref llg) = seq.recognizer {
        if llg.is_stopped() && seq.is_tool_grammar_active() {
            seq.recognizer = SequenceRecognizer::None;
            seq.set_tool_grammar_active(false);
            tracing::debug!("Deactivated tool call grammar (body complete)");
        }
    }

    Ok(second_logprobs_response)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use hanzo_llm_mcp::{Function, Tool, ToolType};

    use super::*;
    use crate::tools::{ToolCallingMatcher, ToolChoice};

    fn weather_tool() -> Tool {
        Tool {
            tp: ToolType::Function,
            function: Function {
                description: Some("Get the current weather for a city.".to_string()),
                name: "get_weather".to_string(),
                parameters: None,
                strict: None,
            },
        }
    }

    fn shared_rng(seed: u64) -> Arc<std::sync::Mutex<Isaac64Rng>> {
        use rand::SeedableRng;
        Arc::new(std::sync::Mutex::new(Isaac64Rng::seed_from_u64(seed)))
    }

    async fn draw(seq: &mut Sequence, rng: &Arc<std::sync::Mutex<Isaac64Rng>>) -> u32 {
        let logits =
            Tensor::new(&[[[0.5f32, 1.0, 0.2, 0.9, 0.7]]], &hanzo_ml::Device::Cpu).unwrap();
        sample_sequence(logits, seq, false, rng.clone(), false, false, false)
            .await
            .unwrap()
            .token
    }

    #[tokio::test]
    async fn a_seeded_request_replays_whatever_the_shared_rng_did() {
        let run = |seed: Option<u64>, shared: u64| async move {
            let mut seq = crate::sequence::test_sequence(vec![1, 2], Some(1.0));
            if let Some(seed) = seed {
                seq.set_seed(seed);
            }
            let rng = shared_rng(shared);
            let mut tokens = Vec::new();
            for _ in 0..24 {
                tokens.push(draw(&mut seq, &rng).await);
            }
            tokens
        };
        assert_eq!(run(Some(3), 0).await, run(Some(3), 99).await);
        assert_ne!(run(Some(3), 0).await, run(Some(4), 0).await);
        assert_ne!(run(None, 0).await, run(None, 99).await);
    }

    #[tokio::test]
    async fn a_think_close_in_progress_is_written_instead_of_sampled() {
        let mut seq = crate::sequence::test_sequence(vec![1, 2], None);
        seq.enable_reasoning(
            crate::reasoning_parsers::ReasoningMode::TagBased,
            Box::new(crate::reasoning_parsers::TagReasoningContext::new_in_think_block()),
        );
        seq.set_thinking_budget(0, vec![4, 2]);
        // Greedy would pick 1; the close's first token comes out instead.
        assert_eq!(draw(&mut seq, &shared_rng(0)).await, 4);
    }

    /// A byte-level tokenizer whose only extra tokens are the think tags: every byte is a token.
    fn byte_tokenizer() -> tokenizers::Tokenizer {
        use tokenizers::pre_tokenizers::byte_level::ByteLevel;

        let mut alphabet: Vec<char> = ByteLevel::alphabet().into_iter().collect();
        alphabet.sort();
        let vocab: serde_json::Map<String, serde_json::Value> = alphabet
            .iter()
            .enumerate()
            .map(|(id, c)| (c.to_string(), serde_json::json!(id)))
            .collect();
        let special = |id: usize, content: &str| {
            serde_json::json!({"id": id, "content": content, "single_word": false, "lstrip": false,
                "rstrip": false, "normalized": false, "special": true})
        };
        let n = alphabet.len();
        let byte_level = serde_json::json!({"type": "ByteLevel", "add_prefix_space": false,
            "trim_offsets": true, "use_regex": true});
        serde_json::json!({
            "version": "1.0", "truncation": null, "padding": null,
            "added_tokens": [special(n, "<think>"), special(n + 1, "</think>")],
            "normalizer": null, "pre_tokenizer": byte_level, "post_processor": null,
            "decoder": byte_level,
            "model": {"type": "BPE", "vocab": vocab, "merges": []},
        })
        .to_string()
        .parse()
        .unwrap()
    }

    fn json_object_recognizer(tokenizer: &tokenizers::Tokenizer) -> SequenceRecognizer {
        let factory = crate::pipeline::llg::build_llg_factory(tokenizer.clone(), None).unwrap();
        let schema = serde_json::json!({
            "type": "object",
            "properties": {"a": {"type": "integer"}},
            "required": ["a"],
            "additionalProperties": false
        });
        let grammar = crate::pipeline::llg::llg_grammar_from_constraint(
            &crate::Constraint::JsonSchema(schema),
        )
        .unwrap()
        .unwrap();
        SequenceRecognizer::Llguidance(Box::new(
            crate::pipeline::llg::constraint_from_llg_grammar(&factory, grammar).unwrap(),
        ))
    }

    /// Draws one token from logits that put everything on `favoured`.
    async fn draw_favouring(seq: &mut Sequence, vocab: usize, favoured: u32) -> u32 {
        let mut logits = vec![0f32; vocab];
        logits[favoured as usize] = 10.0;
        let logits = Tensor::from_vec(logits, (1, 1, vocab), &hanzo_ml::Device::Cpu).unwrap();
        sample_sequence(logits, seq, false, shared_rng(0), false, false, false)
            .await
            .unwrap()
            .token
    }

    fn feed(seq: &mut Sequence, token: u32, text: &str) {
        let logprobs = crate::sampler::Logprobs {
            token,
            logprob: 0.0,
            bytes: None,
            top_logprobs: None,
        };
        seq.add_token(logprobs, text.as_bytes().to_vec(), &None);
    }

    #[tokio::test]
    async fn a_request_grammar_waits_out_the_think_block_and_then_binds_the_answer() {
        let tokenizer = byte_tokenizer();
        let vocab = tokenizer.get_vocab_size(true);
        let id = |t: &str| tokenizer.token_to_id(t).unwrap();
        let (x, close) = (id("x"), id("</think>"));

        let mut seq = crate::sequence::test_sequence(vec![1, 2], None);
        seq.recognizer = json_object_recognizer(&tokenizer);
        seq.enable_reasoning(
            crate::reasoning_parsers::ReasoningMode::TagBased,
            Box::new(crate::reasoning_parsers::TagReasoningContext::new_in_think_block()),
        );
        // Inside the think block the model writes what it likes, `x` is no JSON.
        assert_eq!(draw_favouring(&mut seq, vocab, x).await, x);
        feed(&mut seq, x, "x");
        // The close is the model's own token, taken though the grammar has no `</think>`.
        assert_eq!(draw_favouring(&mut seq, vocab, close).await, close);
        feed(&mut seq, close, "</think>");
        // The answer starts the grammar fresh: `x` is refused, an object opens.
        let first = draw_favouring(&mut seq, vocab, x).await;
        assert_ne!(first, x);
        let opened = tokenizer.id_to_token(first).unwrap();
        assert!(
            ["{", "Ġ", "Ċ", "ĉ", "č"].contains(&opened.as_str()),
            "opened with {opened}"
        );

        // A prompt that wrote no think block is all answer: the grammar binds from the first token.
        let mut seq = crate::sequence::test_sequence(vec![1, 2], None);
        seq.recognizer = json_object_recognizer(&tokenizer);
        assert_ne!(draw_favouring(&mut seq, vocab, x).await, x);
    }

    #[test]
    fn gemma4_tool_call_suppresses_raw_content_without_suffix() {
        let tool = weather_tool();
        let matcher = Arc::new(ToolCallingMatcher::new(ToolChoice::Auto, Some(&[tool])).unwrap());
        let raw = r#"<|tool_call>call:get_weather{city:<|"|>Paris<|"|>}"#;

        let (content, tool_calls) = parse_text_and_tool_calls(raw, Some(matcher)).unwrap();

        assert_eq!(content, None);
        assert_eq!(tool_calls.len(), 1);
        assert_eq!(tool_calls[0].function.name, "get_weather");
        assert_eq!(tool_calls[0].function.arguments, r#"{"city":"Paris"}"#);
    }

    #[test]
    fn reasoning_stream_does_not_fallback_to_raw_delta() {
        let tool = weather_tool();
        let matcher = Arc::new(ToolCallingMatcher::new(ToolChoice::Auto, Some(&[tool])).unwrap());
        let raw = r#"<|tool_call>call:get_weather{city:<|"|>Paris<|"|>}"#;

        let (content, tool_calls) =
            parse_streaming_text_and_tool_calls(None, raw, true, Some(matcher)).unwrap();

        assert_eq!(content, None);
        assert!(tool_calls.is_empty());
    }

    #[test]
    fn a_streamed_call_is_not_content_and_calls_in_the_think_block_are_not_calls() {
        let tool = weather_tool();
        let matcher = Arc::new(
            ToolCallingMatcher::new(ToolChoice::Auto, Some(&[tool]))
                .unwrap()
                .with_xml_calls(true),
        );
        let call = "<tool_call>\n<function=get_weather>\n<parameter=city>\nOslo\n</parameter>\n</function>\n</tool_call>";
        let content = format!("Let me check.\n{call}");
        let raw = format!("I could use <tool_call> here.</think>{content}");
        let (text, calls) =
            parse_streaming_text_and_tool_calls(Some(content), &raw, true, Some(matcher.clone()))
                .unwrap();
        assert_eq!(text.as_deref(), Some("Let me check."));
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.arguments, r#"{"city":"Oslo"}"#);
        // A call written in the reasoning, with no answer yet, is not a call.
        let raw = format!("thinking {call}");
        let (text, calls) =
            parse_streaming_text_and_tool_calls(None, &raw, true, Some(matcher)).unwrap();
        assert_eq!(text, None);
        assert!(calls.is_empty());
    }

    #[test]
    fn non_reasoning_stream_uses_raw_delta() {
        let tool = weather_tool();
        let matcher = Arc::new(ToolCallingMatcher::new(ToolChoice::Auto, Some(&[tool])).unwrap());
        let raw = r#"<|tool_call>call:get_weather{city:<|"|>Paris<|"|>}"#;

        let (content, tool_calls) =
            parse_streaming_text_and_tool_calls(None, raw, false, Some(matcher)).unwrap();

        assert_eq!(content, None);
        assert_eq!(tool_calls.len(), 1);
        assert_eq!(tool_calls[0].function.name, "get_weather");
    }

    #[test]
    fn record_group_finish_does_not_reenter_sequence_group_mutex() {
        use tokio::sync::mpsc::channel;
        use tokio::sync::Mutex;

        use crate::sampler::Sampler;
        use crate::sequence::{ForwardStepTelemetry, SeqStepType, SequenceGroup};
        use crate::speculative::{SpeculativeAttachInfo, SpeculativeAttachKind};

        let make_seq = |is_streaming: bool| {
            let (tx, _rx) = channel(1);
            let sampler =
                Sampler::new(None, 0, None, None, None, None, None, 32, 1.0, 0.0, vec![]).unwrap();
            let group = Arc::new(Mutex::new(SequenceGroup::new(1, is_streaming, false, None)));
            let seq = Sequence::new_waiting(
                vec![1, 2, 3, 4],
                "prompt".to_string(),
                0,
                0,
                1,
                tx,
                sampler,
                vec![],
                vec![],
                None,
                false,
                false,
                group,
                0,
                0,
                SequenceRecognizer::None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                SeqStepType::PromptAndDecode,
                None,
                None,
                None,
                false,
                vec![],
            );
            seq.record_drafts(7, 2);
            seq.record_draft_block_size(8);
            seq.begin_speculative_round();
            for _ in 0..3 {
                seq.record_speculative_committed_token();
            }
            seq.record_speculative_stand_down("slower_than_plain_probe");
            seq.record_plain_decode_step();
            seq.record_forward_step_telemetry(
                ForwardStepTelemetry {
                    cuda_decode_graph_capture: true,
                    cuda_decode_graph_replay: false,
                    cuda_prefill_graph_capture: false,
                    cuda_prefill_graph_replay: false,
                },
                false,
            );
            seq
        };

        let drafter = Some(SpeculativeAttachInfo {
            kind: SpeculativeAttachKind::Dflash { block_size: 8 },
        });
        let before = crate::engine::ledger::totals();

        let non_stream = make_seq(false);
        let usage_non_stream = record_group_finish(drafter.clone(), &non_stream, false);
        let trace_str = crate::engine::ledger::trace_line(
            &usage_non_stream,
            Some("dflash"),
            &non_stream.execution_trace(),
        );
        assert!(trace_str.contains("mode=dflash->dense"));
        assert!(trace_str.contains("spec_rounds=1 spec_committed=3 plain_steps=1"));
        assert!(trace_str.contains("cuda_decode_graph=capture:1,replay:0"));
        assert!(trace_str.contains("stand_down=slower_than_plain_probe"));

        let stream = make_seq(true);
        let _usage_stream = record_group_finish(drafter, &stream, true);
        let after = crate::engine::ledger::totals();
        assert!(after.requests >= before.requests + 2);
        // Mutex remains unlocked after returning.
        assert_eq!(stream.get_mut_group().total_toks, 0);
    }
}
