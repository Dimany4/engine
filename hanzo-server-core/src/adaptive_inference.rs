// Copyright (C) 2026, Hanzo AI, Inc. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

//! Served-path adaptive recurrence (`L=1` default, conservative selective `L=1 -> L=2`,
//! experimental `L=3 <= trained_passes`), explicit execution-mode capability admission, and
//! request-to-usage telemetry tracing (Engine #313).
//!
//! Core invariants:
//! - `L = 1` is ALWAYS the default for normal inference; changing a memory compilation tier
//!   NEVER increases inference depth by itself.
//! - Unsupported modes (`speculative`, `masked_diffusion`, `sparse_attention`) and unsupported
//!   recurrent pass counts fail closed with an explicit error — never silently substituting
//!   another model or backend.
//! - Selective escalation starts at `Passes::Count(1)` (strictly separate from convergence
//!   `Passes::Auto`), requires a measurable operational signal (rejecting verbal self-confidence),
//!   enforces `EscalationBudget`, and cleanly restores the `L = 1` answer on budget overrun or
//!   when the measurable check does not improve.

use std::future::Future;
use std::time::Instant;

use hanzo_engine::recurrence::{device_backend_name, LoopTelemetry, Passes};
use hanzo_engine::{
    AdaptiveRecurrencePolicy, ChatCompletionResponse, Config, EscalationBudget, EscalationDecision,
    EscalationRunResult, EscalationTelemetryRecord, ExecutionUsageSummary,
    MeasurableEscalationSignal,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::openai::ResponseFormat;

/// Explicit execution mode optionally requested on `/v1/chat/completions`.
///
/// When specified, the server verifies the loaded model natively supports the requested mode and
/// fails closed rather than silently falling back or substituting another backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RequestedExecutionMode {
    Standard,
    Speculative,
    MaskedDiffusion,
    SparseAttention,
}

/// Optional per-request opt-in policy for conservative selective adaptive recurrence (`#299`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct AdaptiveRecurrenceRequest {
    /// Opt-in gate enabling selective `L=1 -> L=2` escalation on measurable operational triggers.
    #[serde(default)]
    pub allow_l2_escalation: bool,
    /// Experimental opt-in gate enabling `L=3` escalation (strictly `<= trained_passes`).
    #[serde(default)]
    pub allow_l3_experimental: bool,
    /// Optional override for `EscalationBudget::max_extra_layer_tokens`.
    #[serde(default)]
    pub max_extra_layer_tokens: Option<u64>,
    /// Optional override for `EscalationBudget::max_extra_latency_ms`.
    #[serde(default)]
    pub max_extra_latency_ms: Option<f64>,
    /// Fall back to exact `L=1` baseline when escalated answer does not improve the measurable check.
    #[serde(default)]
    pub fallback_to_l1_if_no_improvement: Option<bool>,
    /// Trigger escalation if `L=1` response fails strict JSON / object schema validation.
    #[serde(default)]
    pub require_json_schema_check: bool,
    /// Trigger escalation if `L=1` tool-call arguments fail strict JSON validation.
    #[serde(default)]
    pub require_tool_call_check: bool,
    /// Optional calibrated top1-top2 logprob margin threshold (escalates when min margin < threshold).
    #[serde(default)]
    pub low_margin_threshold: Option<f64>,
    /// Optional caller-supplied measurable operational signal (verbal self-confidence is rejected).
    #[serde(default)]
    pub custom_signal: Option<MeasurableEscalationSignal>,
}

impl AdaptiveRecurrenceRequest {
    /// Build a concrete [`AdaptiveRecurrencePolicy`] combining process env defaults and request overrides.
    pub fn to_policy(&self) -> AdaptiveRecurrencePolicy {
        let mut policy = AdaptiveRecurrencePolicy::from_env();
        if self.allow_l2_escalation {
            policy.allow_l2_escalation = true;
        }
        if self.allow_l3_experimental {
            policy.allow_l3_experimental = true;
        }
        if let Some(max_tok) = self.max_extra_layer_tokens {
            policy.budget.max_extra_layer_tokens = max_tok;
        }
        if let Some(max_ms) = self.max_extra_latency_ms {
            policy.budget.max_extra_latency_ms = max_ms;
        }
        if let Some(fb) = self.fallback_to_l1_if_no_improvement {
            policy.fallback_to_l1_if_no_improvement = fb;
        }
        policy
    }

    /// Highest target pass depth this request could escalate to (`1`, `2`, or `3`).
    pub fn target_escalation_passes(&self, policy: &AdaptiveRecurrencePolicy) -> usize {
        if policy.allow_l3_experimental {
            3
        } else if policy.allow_l2_escalation {
            2
        } else {
            1
        }
    }
}

/// Fail-closed capability admission check executed before dispatching any served inference request.
///
/// Guarantees:
/// - Explicit `execution_mode` (`speculative`, `masked_diffusion`, `sparse_attention`) is verified
///   against the loaded model's real capabilities — never silently substituted.
/// - Explicit `passes` (`auto` or `> 1`) and opt-in `adaptive_recurrence` require compatible
///   trained loop weights on the loaded model.
/// - Streaming `adaptive_recurrence` is refused because `L=1 -> L=2` fallback must evaluate the
///   `L=1` answer before committing output.
pub fn validate_execution_capabilities(
    model_id: &str,
    config: &Config,
    passes: Option<Passes>,
    adaptive: Option<&AdaptiveRecurrenceRequest>,
    execution_mode: Option<RequestedExecutionMode>,
    is_streaming: bool,
) -> Result<(), String> {
    if let Some(mode) = execution_mode {
        match mode {
            RequestedExecutionMode::Standard => {}
            RequestedExecutionMode::Speculative => {
                if config.drafter.is_none() {
                    return Err(format!(
                        "unsupported_execution_mode: speculative generation requested but model '{model_id}' has no speculative drafter attached; refusing silent substitution"
                    ));
                }
            }
            RequestedExecutionMode::MaskedDiffusion => {
                if !config.masked_diffusion_supported {
                    return Err(format!(
                        "unsupported_execution_mode: masked_diffusion requested but model '{model_id}' does not natively support masked diffusion; refusing silent substitution"
                    ));
                }
            }
            RequestedExecutionMode::SparseAttention => {
                if config.lsa_min_trigger.is_none() && config.indexer_budget.is_none() {
                    return Err(format!(
                        "unsupported_execution_mode: sparse_attention requested but model '{model_id}' has no LSA or sparse indexer configured; refusing silent substitution"
                    ));
                }
            }
        }
    }

    if let Some(p) = passes {
        match (config.recurrence_limits, p) {
            (None, Passes::Count(1)) => {}
            (None, Passes::Auto) => {
                return Err(format!(
                    "unsupported_recurrence: passes=\"auto\" requested but model '{model_id}' has no compatible loop weights; refusing silent substitution"
                ));
            }
            (None, Passes::Adaptive) => {
                return Err(format!(
                    "unsupported_recurrence: passes=\"adaptive\" requested but model '{model_id}' has no compatible loop weights; refusing silent substitution"
                ));
            }
            (None, Passes::Count(n)) => {
                return Err(format!(
                    "unsupported_recurrence: passes={n} requested but model '{model_id}' has no compatible loop weights; refusing silent substitution"
                ));
            }
            (Some(lim), Passes::Count(n)) if !(1..=lim.max).contains(&n) => {
                return Err(format!(
                    "unsupported_recurrence: passes={n} exceeds model '{model_id}' loop limit 1..={}",
                    lim.max
                ));
            }
            (Some(_), _) => {}
        }
    }

    if let Some(req) = adaptive {
        let policy = req.to_policy();
        policy.budget.validate()?;
        if let Some(ref sig) = req.custom_signal {
            sig.validate()?;
        }
        let wants_escalation = policy.allow_l2_escalation || policy.allow_l3_experimental;
        if wants_escalation {
            if is_streaming {
                return Err(
                    "unsupported_recurrence: selective adaptive_recurrence escalation requires stream=false so L=1 fallback can be evaluated before emitting output".to_string(),
                );
            }
            let trained = config.recurrence_trained_passes.unwrap_or(1);
            if config.recurrence_limits.is_none() || trained < 2 {
                return Err(format!(
                    "unsupported_recurrence: selective adaptive_recurrence requested but model '{model_id}' has no compatible trained loop weights (trained_passes={trained}); refusing silent substitution"
                ));
            }
            let needed = req.target_escalation_passes(&policy);
            if needed > trained {
                return Err(format!(
                    "unsupported_recurrence: selective L={needed} exceeds model '{model_id}' trained_passes={trained}; refusing untrained extrapolation"
                ));
            }
        }
    }

    Ok(())
}

/// Evaluate strict JSON/schema validity of a served response's primary assistant text.
fn check_json_schema_response(
    resp: &ChatCompletionResponse,
    response_format: Option<&ResponseFormat>,
) -> Result<(), String> {
    let text = resp
        .choices
        .first()
        .and_then(|c| c.message.content.as_deref())
        .unwrap_or("")
        .trim();
    if text.is_empty() {
        return Err("empty response content when JSON schema output was required".to_string());
    }
    let parsed: Value = serde_json::from_str(text)
        .map_err(|e| format!("strict raw JSON parse failed on L=1 answer: {e}"))?;
    match response_format {
        Some(ResponseFormat::JsonObject) => {
            if !parsed.is_object() {
                return Err("response_format=json_object requires a top-level JSON object".into());
            }
        }
        Some(ResponseFormat::JsonSchema { json_schema }) => {
            if let Some(required) = json_schema.schema.get("required").and_then(Value::as_array) {
                let Some(obj) = parsed.as_object() else {
                    return Err("json_schema requires a JSON object with required keys".into());
                };
                for req_key in required.iter().filter_map(Value::as_str) {
                    if !obj.contains_key(req_key) {
                        return Err(format!("missing required JSON schema field '{req_key}'"));
                    }
                }
            }
        }
        _ => {}
    }
    Ok(())
}

/// Evaluate strict JSON validity of emitted tool-call arguments at tool-call boundaries.
fn check_tool_call_boundaries(resp: &ChatCompletionResponse) -> Result<(), String> {
    let Some(choice) = resp.choices.first() else {
        return Err("missing choice for tool-call boundary verification".into());
    };
    let Some(tool_calls) = choice.message.tool_calls.as_ref() else {
        return Ok(());
    };
    for tc in tool_calls {
        if tc.function.name.trim().is_empty() {
            return Err("tool call has empty function name".into());
        }
        let parsed: Value = serde_json::from_str(&tc.function.arguments).map_err(|e| {
            format!(
                "tool call '{}' has malformed JSON arguments: {e}",
                tc.function.name
            )
        })?;
        if !parsed.is_object() {
            return Err(format!(
                "tool call '{}' arguments must be a JSON object",
                tc.function.name
            ));
        }
    }
    Ok(())
}

/// Compute minimum measured top1-top2 logprob margin from `choice.logprobs` (if requested).
fn min_top1_top2_margin(resp: &ChatCompletionResponse) -> Option<f64> {
    let content = resp.choices.first()?.logprobs.as_ref()?.content.as_ref()?;
    let mut min_margin: Option<f64> = None;
    for tok in content {
        if tok.top_logprobs.len() >= 2 {
            let mut vals: Vec<f64> = tok
                .top_logprobs
                .iter()
                .map(|t| f64::from(t.logprob))
                .filter(|v| v.is_finite())
                .collect();
            if vals.len() >= 2 {
                vals.sort_by(|a, b| b.total_cmp(a));
                let margin = (vals[0] - vals[1]).max(0.0);
                min_margin = Some(match min_margin {
                    Some(prev) => prev.min(margin),
                    None => margin,
                });
            }
        }
    }
    min_margin
}

/// Evaluate measurable operational triggers on an `L=1` served response.
pub fn evaluate_served_response_signal(
    req: &AdaptiveRecurrenceRequest,
    response_format: Option<&ResponseFormat>,
    resp: &ChatCompletionResponse,
) -> Option<MeasurableEscalationSignal> {
    let want_json = req.require_json_schema_check
        || matches!(
            response_format,
            Some(ResponseFormat::JsonObject | ResponseFormat::JsonSchema { .. })
        );
    if want_json {
        if let Err(detail) = check_json_schema_response(resp, response_format) {
            return Some(MeasurableEscalationSignal::FailedSchemaValidation { detail });
        }
    }
    if req.require_tool_call_check {
        if let Err(detail) = check_tool_call_boundaries(resp) {
            return Some(MeasurableEscalationSignal::FailedSchemaValidation { detail });
        }
    }
    if let Some(thresh) = req.low_margin_threshold {
        if let Some(margin) = min_top1_top2_margin(resp) {
            if margin < thresh {
                return Some(MeasurableEscalationSignal::CalibratedUncertainty {
                    metric_name: "top1_top2_logprob_margin_deficit".to_string(),
                    value: (thresh - margin).max(0.0),
                    threshold: 1e-9,
                });
            }
        }
    }
    req.custom_signal.clone()
}

/// Evaluate whether an escalated candidate response improved the measurable operational check
/// relative to the `L=1` baseline.
fn escalated_response_improved(
    req: &AdaptiveRecurrenceRequest,
    response_format: Option<&ResponseFormat>,
    baseline: &ChatCompletionResponse,
    candidate: &ChatCompletionResponse,
) -> Option<bool> {
    let want_json = req.require_json_schema_check
        || matches!(
            response_format,
            Some(ResponseFormat::JsonObject | ResponseFormat::JsonSchema { .. })
        );
    if want_json {
        let base_ok = check_json_schema_response(baseline, response_format).is_ok();
        let cand_ok = check_json_schema_response(candidate, response_format).is_ok();
        return Some(!base_ok && cand_ok);
    }
    if req.require_tool_call_check {
        let base_ok = check_tool_call_boundaries(baseline).is_ok();
        let cand_ok = check_tool_call_boundaries(candidate).is_ok();
        return Some(!base_ok && cand_ok);
    }
    if let Some(thresh) = req.low_margin_threshold {
        if let (Some(b), Some(c)) = (
            min_top1_top2_margin(baseline),
            min_top1_top2_margin(candidate),
        ) {
            return Some(c > b && c >= thresh);
        }
    }
    None
}

fn stamp_selective_telemetry(
    resp: &mut ChatCompletionResponse,
    backend: &str,
    trained_passes: usize,
    passes_requested: usize,
    passes_selected: usize,
    passes_executed: usize,
    exit_reason: &str,
    selective: Option<EscalationTelemetryRecord>,
) {
    let lt = resp
        .usage
        .loop_telemetry
        .get_or_insert_with(LoopTelemetry::default);
    lt.backend = Some(backend.to_string());
    lt.passes_requested = passes_requested;
    lt.auto = false;
    lt.passes_selected = passes_selected;
    lt.passes_executed = passes_executed;
    lt.trained_passes = Some(trained_passes);
    lt.exit_reason = Some(exit_reason.to_string());
    let escalation_reason = selective.as_ref().map(|s| s.decision_reason.clone());
    let extra_layer_tokens_used = selective
        .as_ref()
        .map(|s| s.extra_layer_tokens_used)
        .unwrap_or(0);
    let extra_wall_ms = selective.as_ref().map(|s| s.extra_wall_ms).unwrap_or(0.0);
    let fell_back_to_baseline = selective.as_ref().is_some_and(|s| s.fell_back_to_baseline);
    lt.selective_escalation = selective;

    let accepted_draft_tokens = resp.usage.draft_accepted;
    let exec = resp
        .usage
        .execution
        .get_or_insert_with(|| ExecutionUsageSummary {
            first_token_us: None,
            token_span_us: None,
            backend: backend.to_string(),
            attention_mode: "dense".to_string(),
            generation_mode: if resp.usage.draft_tokens > 0 {
                "speculative".to_string()
            } else {
                "autoregressive".to_string()
            },
            passes_requested,
            passes_selected,
            passes_executed,
            exit_reason: exit_reason.to_string(),
            lsa_active: false,
            speculative_rounds: 0,
            speculative_committed_tokens: 0,
            accepted_draft_tokens,
            speculative_stand_down_reason: None,
            escalation_reason: escalation_reason.clone(),
            extra_layer_tokens_used,
            extra_wall_ms,
            fell_back_to_baseline,
        });
    exec.backend = backend.to_string();
    exec.passes_requested = passes_requested;
    exec.passes_selected = passes_selected;
    exec.passes_executed = passes_executed;
    exec.exit_reason = exit_reason.to_string();
    exec.accepted_draft_tokens = accepted_draft_tokens;
    exec.escalation_reason = escalation_reason;
    exec.extra_layer_tokens_used = extra_layer_tokens_used;
    exec.extra_wall_ms = extra_wall_ms;
    exec.fell_back_to_baseline = fell_back_to_baseline;
}

/// Execute conservative selective adaptive recurrence (`#299`) over a served inference closure:
/// always starts at `Passes::Count(1)`, evaluates measurable operational triggers, escalates to
/// `L=2` (or experimental `L=3 <= trained_passes`) only when approved within `EscalationBudget`,
/// and cleanly falls back to the exact `L=1` response on budget overrun or lack of improvement.
#[allow(clippy::too_many_arguments)]
pub async fn execute_served_adaptive_recurrence<F, Fut, E>(
    request_id: &str,
    config: &Config,
    adaptive: &AdaptiveRecurrenceRequest,
    response_format: Option<&ResponseFormat>,
    mut run_pass: F,
) -> Result<ChatCompletionResponse, E>
where
    F: FnMut(Passes) -> Fut,
    Fut: Future<Output = Result<ChatCompletionResponse, E>>,
{
    let policy = adaptive.to_policy();
    let backend = device_backend_name(&config.device);
    let trained_passes = config.recurrence_trained_passes.unwrap_or(1);
    let span_layers = config.recurrence_span_layers.unwrap_or(16) as u64;

    // 1. Always execute L=1 baseline first (never Passes::Auto, strictly independent of memory tier).
    let init_passes = policy.select_initial_request_passes(0);
    let mut baseline = run_pass(init_passes).await?;

    // 2. Evaluate measurable operational triggers on L=1 output.
    let Some(signal) = evaluate_served_response_signal(adaptive, response_format, &baseline) else {
        stamp_selective_telemetry(
            &mut baseline,
            backend,
            trained_passes,
            1,
            1,
            1,
            "selective_l1_baseline",
            None,
        );
        return Ok(baseline);
    };

    let target_l = adaptive.target_escalation_passes(&policy);
    let total_toks = baseline.usage.total_tokens.max(1) as u64;
    let est_extra_layer_tokens = (target_l.saturating_sub(1) as u64)
        .saturating_mul(span_layers)
        .saturating_mul(total_toks);

    // 3. Plan escalation via #299 AdaptiveRecurrencePolicy.
    let decision = policy.plan_escalation(
        1,
        target_l,
        &signal,
        trained_passes,
        est_extra_layer_tokens,
        None,
    );
    match decision {
        EscalationDecision::StayAtBaseline { passes, reason } => {
            let record = EscalationTelemetryRecord {
                request_id: request_id.to_string(),
                trigger: signal,
                from_passes: passes,
                to_passes: passes,
                extra_layer_tokens_used: 0,
                extra_wall_ms: 0.0,
                answer_changed: false,
                improved_scored_check: None,
                fell_back_to_baseline: false,
                decision_reason: reason,
            };
            stamp_selective_telemetry(
                &mut baseline,
                backend,
                trained_passes,
                passes,
                passes,
                passes,
                "selective_blocked_by_policy",
                Some(record),
            );
            Ok(baseline)
        }
        EscalationDecision::Escalate {
            from_passes,
            to_passes,
            ..
        } => {
            let t0 = Instant::now();
            let candidate = run_pass(Passes::Count(to_passes)).await?;
            let extra_wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let cand_tokens = candidate.usage.total_tokens.max(1) as u64;
            let extra_layer_tokens_used = (to_passes.saturating_sub(from_passes) as u64)
                .saturating_mul(span_layers)
                .saturating_mul(cand_tokens);
            let improved =
                escalated_response_improved(adaptive, response_format, &baseline, &candidate);

            let base_text = baseline
                .choices
                .first()
                .and_then(|c| c.message.content.clone())
                .unwrap_or_default();
            let cand_text = candidate
                .choices
                .first()
                .and_then(|c| c.message.content.clone())
                .unwrap_or_default();

            let outcome = policy.finalize_escalation(
                request_id,
                signal,
                from_passes,
                to_passes,
                base_text,
                EscalationRunResult {
                    candidate_answer: cand_text,
                    extra_layer_tokens_used,
                    extra_wall_ms,
                    improved_scored_check: improved,
                },
            );

            let exit_reason = if outcome.telemetry.fell_back_to_baseline {
                if !policy
                    .budget
                    .within_budget(extra_layer_tokens_used, extra_wall_ms)
                {
                    "selective_fallback_to_l1_budget"
                } else {
                    "selective_fallback_to_l1_no_improvement"
                }
            } else if outcome.selected_passes == 2 {
                "selective_l2_accepted"
            } else {
                "selective_l3_accepted"
            };

            // A policy request is not evidence of an extra lap. Capture the
            // candidate before fallback replaces it with the baseline response.
            let executed = candidate
                .usage
                .loop_telemetry
                .as_ref()
                .filter(|t| t.steps > 0 && t.total_passes_executed >= t.passes_executed)
                .map_or(0, |t| t.passes_executed);
            let mut selected_resp = if outcome.telemetry.fell_back_to_baseline {
                baseline
            } else {
                candidate
            };
            stamp_selective_telemetry(
                &mut selected_resp,
                backend,
                trained_passes,
                to_passes,
                outcome.selected_passes,
                executed,
                exit_reason,
                Some(outcome.telemetry),
            );
            Ok(selected_resp)
        }
    }
}

/// Validate that a bounded `EscalationBudget` matches the explicit policy contract.
#[allow(dead_code)]
pub fn default_escalation_budget() -> EscalationBudget {
    EscalationBudget::default()
}

#[cfg(test)]
#[path = "adaptive_inference_tests.rs"]
mod tests;
