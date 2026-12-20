// Copyright (C) 2026, Hanzo AI, Inc. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use hanzo_engine::attention::LsaConfig;
use hanzo_engine::recurrence::{Limits, Passes};
use hanzo_engine::{
    ChatCompletionResponse, Choice, Config, ExecutionUsageSummary, MeasurableEscalationSignal,
    Modalities, ModelCategory, ModelKind, ResponseMessage, SupportedModality, Usage,
};
use hanzo_ml::Device;
use serde_json::json;

use super::*;
use crate::openai::ResponseFormat;
use crate::shape;

fn base_config(looped_trained: Option<usize>, has_drafter: bool, has_lsa: bool) -> Config {
    Config {
        kind: ModelKind::Normal,
        device: Device::Cpu,
        category: ModelCategory::Text,
        modalities: Modalities {
            input: vec![SupportedModality::Text],
            output: vec![SupportedModality::Text],
        },
        max_seq_len: Some(131_072),
        generation_defaults: None,
        context: Some(131_072),
        slots: 4,
        drafter: if has_drafter {
            Some(hanzo_engine::speculative::SpeculativeAttachInfo::dflash(8))
        } else {
            None
        },
        indexer_budget: None,
        chat_template: None,
        vocab_size: Some(151_936),
        recurrence_limits: looped_trained.map(|max| Limits { default: 1, max }),
        recurrence_trained_passes: looped_trained,
        recurrence_span_layers: looped_trained.map(|_| 16),
        lsa_min_trigger: has_lsa.then_some(4096),
        masked_diffusion_supported: false,
    }
}

fn observed_second_pass(content: &str, prompt: usize, completion: usize) -> ChatCompletionResponse {
    let mut reply = mock_chat_response(content, prompt, completion);
    reply.usage.loop_telemetry = Some(LoopTelemetry {
        steps: 1,
        total_passes_executed: 2,
        passes_executed: 2,
        ..Default::default()
    });
    reply
}

fn mock_chat_response(
    content: &str,
    prompt_tokens: usize,
    completion_tokens: usize,
) -> ChatCompletionResponse {
    ChatCompletionResponse {
        id: "chatcmpl-313".to_string(),
        choices: vec![Choice {
            finish_reason: "stop".to_string(),
            index: 0,
            message: ResponseMessage {
                content: Some(content.to_string()),
                role: "assistant".to_string(),
                tool_calls: None,
                reasoning_content: None,
            },
            logprobs: None,
        }],
        created: 0,
        model: "zen7".to_string(),
        system_fingerprint: "local".to_string(),
        object: "chat.completion".to_string(),
        usage: Usage {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens + completion_tokens,
            ..Usage::default()
        },
        agentic_tool_calls: None,
        files: None,
        session_id: None,
    }
}

#[test]
fn capability_admission_fails_closed_without_silent_substitution() {
    let plain = base_config(None, false, false);
    assert!(validate_execution_capabilities("zen7", &plain, None, None, None, false).is_ok());
    assert!(validate_execution_capabilities(
        "zen7",
        &plain,
        Some(Passes::Count(1)),
        None,
        Some(RequestedExecutionMode::Standard),
        false
    )
    .is_ok());

    // Unsupported modes MUST fail closed (never silently substitute).
    assert!(validate_execution_capabilities(
        "zen7",
        &plain,
        None,
        None,
        Some(RequestedExecutionMode::Speculative),
        false
    )
    .unwrap_err()
    .contains("refusing silent substitution"));

    assert!(validate_execution_capabilities(
        "zen7",
        &plain,
        None,
        None,
        Some(RequestedExecutionMode::MaskedDiffusion),
        false
    )
    .unwrap_err()
    .contains("masked diffusion"));

    assert!(validate_execution_capabilities(
        "zen7",
        &plain,
        None,
        None,
        Some(RequestedExecutionMode::SparseAttention),
        false
    )
    .unwrap_err()
    .contains("LSA or sparse indexer"));

    // Unlooped model refuses Auto, L=2, and opt-in adaptive escalation.
    assert!(
        validate_execution_capabilities("zen7", &plain, Some(Passes::Auto), None, None, false)
            .is_err()
    );
    assert!(validate_execution_capabilities(
        "zen7",
        &plain,
        Some(Passes::Count(2)),
        None,
        None,
        false
    )
    .is_err());
    let adapt_l2 = AdaptiveRecurrenceRequest {
        allow_l2_escalation: true,
        ..Default::default()
    };
    assert!(
        validate_execution_capabilities("zen7", &plain, None, Some(&adapt_l2), None, false)
            .is_err()
    );

    // Compatible looped + drafter + LSA model admits explicit supported modes and enforces trained_passes.
    let full = base_config(Some(2), true, true);
    assert!(validate_execution_capabilities(
        "zen7",
        &full,
        None,
        Some(&adapt_l2),
        Some(RequestedExecutionMode::Speculative),
        false
    )
    .is_ok());
    assert!(validate_execution_capabilities(
        "zen7",
        &full,
        None,
        None,
        Some(RequestedExecutionMode::SparseAttention),
        false
    )
    .is_ok());
    // L=3 exceeds trained_passes=2 -> fail closed!
    let adapt_l3 = AdaptiveRecurrenceRequest {
        allow_l2_escalation: true,
        allow_l3_experimental: true,
        ..Default::default()
    };
    assert!(
        validate_execution_capabilities("zen7", &full, None, Some(&adapt_l3), None, false)
            .unwrap_err()
            .contains("trained_passes=2")
    );
    // Streaming selective adaptive recurrence refused (must buffer L=1 before deciding fallback).
    assert!(
        validate_execution_capabilities("zen7", &full, None, Some(&adapt_l2), None, true)
            .unwrap_err()
            .contains("stream=false")
    );
    // Verbal self-confidence custom signal refused fail-closed.
    let verbal = AdaptiveRecurrenceRequest {
        allow_l2_escalation: true,
        custom_signal: Some(MeasurableEscalationSignal::CalibratedUncertainty {
            metric_name: "verbal_confidence_score".into(),
            value: 0.9,
            threshold: 0.5,
        }),
        ..Default::default()
    };
    assert!(
        validate_execution_capabilities("zen7", &full, None, Some(&verbal), None, false)
            .unwrap_err()
            .contains("verbal self-confidence")
    );
}

#[tokio::test]
async fn selective_admission_cannot_synthesize_lap_observations() {
    let cfg = base_config(Some(3), false, false);
    let adaptive = AdaptiveRecurrenceRequest {
        allow_l2_escalation: true,
        require_json_schema_check: true,
        ..Default::default()
    };
    for observed in [None, Some(1)] {
        let resp = execute_served_adaptive_recurrence(
            "req-missing-depth",
            &cfg,
            &adaptive,
            Some(&ResponseFormat::JsonObject),
            |passes| async move {
                match passes {
                    Passes::Count(1) => Ok::<_, String>(mock_chat_response("bad", 16, 4)),
                    Passes::Count(2) => {
                        let mut candidate = mock_chat_response(r#"{"ok":true}"#, 16, 4);
                        if let Some(n) = observed {
                            candidate.usage.loop_telemetry = Some(LoopTelemetry {
                                steps: 1,
                                passes_executed: n,
                                total_passes_executed: n,
                                ..Default::default()
                            });
                        }
                        Ok(candidate)
                    }
                    other => Err(format!("unexpected {other:?}")),
                }
            },
        )
        .await
        .unwrap();
        let trace = resp.usage.execution.unwrap();
        assert_eq!(trace.passes_requested, 2);
        assert_eq!(trace.passes_executed, observed.unwrap_or(0));
        assert_eq!(
            resp.usage.loop_telemetry.unwrap().passes_executed,
            trace.passes_executed
        );
    }
}

#[tokio::test]
async fn served_selective_recurrence_escalates_l1_to_l2_on_json_failure_and_accepts_improvement() {
    let cfg = base_config(Some(3), false, false);
    let adaptive = AdaptiveRecurrenceRequest {
        allow_l2_escalation: true,
        require_json_schema_check: true,
        ..Default::default()
    };
    let calls = Arc::new(AtomicUsize::new(0));
    let calls_cl = Arc::clone(&calls);
    let resp = execute_served_adaptive_recurrence(
        "req-json-l2",
        &cfg,
        &adaptive,
        Some(&ResponseFormat::JsonObject),
        move |passes| {
            let calls_inner = Arc::clone(&calls_cl);
            async move {
                calls_inner.fetch_add(1, Ordering::SeqCst);
                match passes {
                    Passes::Count(1) => Ok::<_, String>(mock_chat_response("{broken json", 32, 8)),
                    Passes::Count(2) => {
                        Ok::<_, String>(observed_second_pass(r#"{"status":"ok"}"#, 32, 8))
                    }
                    other => Err(format!("unexpected passes {other:?}")),
                }
            }
        },
    )
    .await
    .unwrap();

    assert_eq!(calls.load(Ordering::SeqCst), 2, "must execute L=1 then L=2");
    assert_eq!(
        resp.choices[0].message.content.as_deref(),
        Some(r#"{"status":"ok"}"#)
    );
    let lt = resp.usage.loop_telemetry.as_ref().unwrap();
    assert_eq!(lt.backend.as_deref(), Some("cpu"));
    assert_eq!(lt.passes_requested, 2);
    assert_eq!(lt.passes_selected, 2);
    assert_eq!(lt.passes_executed, 2);
    assert_eq!(lt.exit_reason.as_deref(), Some("selective_l2_accepted"));
    let sel = lt.selective_escalation.as_ref().unwrap();
    assert!(sel.answer_changed);
    assert_eq!(sel.improved_scored_check, Some(true));
    assert!(!sel.fell_back_to_baseline);

    let t = shape::timings(&resp.usage);
    assert_eq!(t["execution"]["backend"], "cpu");
    assert_eq!(t["execution"]["passes_selected"], 2);
    assert_eq!(t["execution"]["exit_reason"], "selective_l2_accepted");
    assert_eq!(t["loop"]["exit_reason"], "selective_l2_accepted");
}

#[tokio::test]
async fn served_selective_recurrence_falls_back_to_exact_l1_when_unimproved_or_over_budget() {
    let cfg = base_config(Some(3), false, false);

    // Case 1: L=2 also returns invalid JSON -> cleanly restores exact L=1 baseline.
    let adaptive = AdaptiveRecurrenceRequest {
        allow_l2_escalation: true,
        require_json_schema_check: true,
        ..Default::default()
    };
    let resp_no_imp = execute_served_adaptive_recurrence(
        "req-fallback-noimp",
        &cfg,
        &adaptive,
        Some(&ResponseFormat::JsonObject),
        |passes| async move {
            match passes {
                Passes::Count(1) => Ok::<_, String>(mock_chat_response("l1_broken", 16, 4)),
                Passes::Count(2) => Ok::<_, String>(observed_second_pass("l2_still_broken", 16, 4)),
                other => Err(format!("unexpected {other:?}")),
            }
        },
    )
    .await
    .unwrap();
    assert_eq!(
        resp_no_imp.choices[0].message.content.as_deref(),
        Some("l1_broken")
    );
    let lt = resp_no_imp.usage.loop_telemetry.as_ref().unwrap();
    assert_eq!(lt.passes_selected, 1);
    assert_eq!(lt.passes_executed, 2);
    assert_eq!(
        lt.exit_reason.as_deref(),
        Some("selective_fallback_to_l1_no_improvement")
    );
    assert!(
        lt.selective_escalation
            .as_ref()
            .unwrap()
            .fell_back_to_baseline
    );

    // Case 2: L=1 already satisfies schema -> zero escalation, stays at L=1 (1 call only).
    let calls = Arc::new(AtomicUsize::new(0));
    let calls_cl = Arc::clone(&calls);
    let resp_clean = execute_served_adaptive_recurrence(
        "req-l1-clean",
        &cfg,
        &adaptive,
        Some(&ResponseFormat::JsonObject),
        move |passes| {
            let c = Arc::clone(&calls_cl);
            async move {
                c.fetch_add(1, Ordering::SeqCst);
                assert_eq!(passes, Passes::Count(1));
                Ok::<_, String>(mock_chat_response(r#"{"valid":true}"#, 16, 4))
            }
        },
    )
    .await
    .unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    let lt_clean = resp_clean.usage.loop_telemetry.as_ref().unwrap();
    assert_eq!(lt_clean.passes_selected, 1);
    assert_eq!(lt_clean.passes_executed, 1);
    assert_eq!(
        lt_clean.exit_reason.as_deref(),
        Some("selective_l1_baseline")
    );

    // Case 3: Tight compute budget blocks L=2 pre-flight -> stays at L=1 (1 call only).
    let tight = AdaptiveRecurrenceRequest {
        allow_l2_escalation: true,
        require_json_schema_check: true,
        max_extra_layer_tokens: Some(10),
        ..Default::default()
    };
    let calls_tight = Arc::new(AtomicUsize::new(0));
    let calls_tight_cl = Arc::clone(&calls_tight);
    let resp_blocked = execute_served_adaptive_recurrence(
        "req-budget-block",
        &cfg,
        &tight,
        Some(&ResponseFormat::JsonObject),
        move |passes| {
            let c = Arc::clone(&calls_tight_cl);
            async move {
                c.fetch_add(1, Ordering::SeqCst);
                assert_eq!(passes, Passes::Count(1));
                Ok::<_, String>(mock_chat_response("broken", 64, 16))
            }
        },
    )
    .await
    .unwrap();
    assert_eq!(calls_tight.load(Ordering::SeqCst), 1);
    assert_eq!(
        resp_blocked
            .usage
            .loop_telemetry
            .as_ref()
            .unwrap()
            .exit_reason
            .as_deref(),
        Some("selective_blocked_by_policy")
    );
}

#[test]
fn lsa_sparse_attention_crossover_and_usage_execution_shape() {
    let lsa = LsaConfig::zen7_35b();
    let trigger = lsa.min_trigger();
    assert!(!lsa.active_for_seq_len(trigger));
    assert!(lsa.active_for_seq_len(trigger + 1));

    let u = Usage {
        prompt_tokens: 8192,
        completion_tokens: 64,
        total_tokens: 8256,
        draft_tokens: 48,
        draft_accepted: 36,
        execution: Some(ExecutionUsageSummary {
            first_token_us: None,
            token_span_us: None,
            backend: "cuda".to_string(),
            attention_mode: "lsa_sparse".to_string(),
            generation_mode: "speculative".to_string(),
            passes_requested: 1,
            passes_selected: 1,
            passes_executed: 1,
            exit_reason: "single_pass_default".to_string(),
            lsa_active: true,
            speculative_rounds: 6,
            speculative_committed_tokens: 42,
            accepted_draft_tokens: 36,
            speculative_stand_down_reason: None,
            escalation_reason: None,
            extra_layer_tokens_used: 0,
            extra_wall_ms: 0.0,
            fell_back_to_baseline: false,
        }),
        ..Usage::default()
    };
    let t = shape::timings(&u);
    assert_eq!(
        t["execution"],
        json!({
            "backend": "cuda",
            "attention_mode": "lsa_sparse",
            "generation_mode": "speculative",
            "passes_requested": 1,
            "passes_selected": 1,
            "passes_executed": 1,
            "exit_reason": "single_pass_default",
            "lsa_active": true,
            "speculative_rounds": 6,
            "speculative_committed_tokens": 42,
            "accepted_draft_tokens": 36,
            "extra_layer_tokens_used": 0,
            "extra_wall_ms": 0.0,
            "fell_back_to_baseline": false,
        })
    );
}
