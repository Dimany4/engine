// Copyright (C) 2026, Hanzo AI, Inc. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Deterministic Adaptive Recovery Hook for inference streams and completions.
//!
//! Detects and applies bounded recovery for two degenerate inference failure modes:
//! 1. **Premature reasoning termination**: unclosed `<think>` / `<|channel>` blocks or empty
//!    final answer after chain-of-thought reasoning.
//! 2. **Repetition loops (n-gram stall detection)**: word/token n-gram repeats, repeated line
//!    stalls, A-B-A-B alternating oscillations, and periodic character-span loops.
//!
//! **Strict Frozen-Benchmark Purity Invariant**:
//! - Disabled by default (`AdaptiveRecoveryConfig::default().enabled == false`, gated behind
//!   `ENGINE_ADAPTIVE_RECOVERY` / `HANZO_ADAPTIVE_RECOVERY` or explicit per-request opt-in).
//! - When `enabled == false` (`HMEM=OFF` / `recovery=off`), BOTH streaming and non-streaming
//!   hooks are pure zero-mutation passthroughs leaving model outputs **100% bit-identical**.
//! - When enabled, all recovery escalation parameters (`presence_penalty`, `budget_multiplier`,
//!   `max_attempts`) are strictly clamped against [`ImmutableSafetyBoundary`].

use std::collections::HashMap;
use std::future::Future;

use serde::{Deserialize, Serialize};

use crate::memory::kai_governance::{ImmutableSafetyBoundary, TaskDifficulty};
use crate::reasoning_parsers::tag_based::{
    CHANNEL_CLOSE_TAG, CHANNEL_OPEN_TAG, THINK_CLOSE_TAG, THINK_OPEN_TAG,
};
use crate::ChatCompletionResponse;

/// Primary env var enabling adaptive recovery (default `false`).
pub const ENGINE_ADAPTIVE_RECOVERY_ENV: &str = "ENGINE_ADAPTIVE_RECOVERY";
/// Legacy/ecosystem env var enabling adaptive recovery (default `false`).
pub const HANZO_ADAPTIVE_RECOVERY_ENV: &str = "HANZO_ADAPTIVE_RECOVERY";

const PENALTY_LADDER: [f32; 4] = [0.25, 0.45, 0.65, 0.80];
const MULTIPLIER_LADDER: [f64; 4] = [1.5, 2.0, 2.5, 3.0];

/// Configuration for the deterministic Adaptive Recovery Hook.
///
/// Strictly OFF by default (`enabled: false`) to guarantee 100% bit-identical frozen-benchmark
/// behavior whenever recovery is disabled.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AdaptiveRecoveryConfig {
    /// Master opt-in switch. Default `false` (strict passthrough).
    #[serde(default)]
    pub enabled: bool,
    /// Enable unclosed `<think>` / empty-answer premature termination detection.
    #[serde(default = "default_true")]
    pub detect_premature_reasoning_stop: bool,
    /// Enable deterministic n-gram & oscillation repetition loop detection.
    #[serde(default = "default_true")]
    pub detect_repetition_loops: bool,
    /// Word/token n-gram length for repetition stall detection (default `6`).
    #[serde(default = "default_ngram_size")]
    pub ngram_size: usize,
    /// Number of n-gram repetitions triggering loop recovery (default `3`).
    #[serde(default = "default_ngram_repeat_threshold")]
    pub ngram_repeat_threshold: usize,
    /// Minimum character span length for periodic no-space loop detection (default `16`).
    #[serde(default = "default_char_period_min_len")]
    pub char_period_min_len: usize,
    /// Maximum bounded recovery attempts (clamped to `<= 3` by [`ImmutableSafetyBoundary`]).
    #[serde(default = "default_max_recovery_attempts")]
    pub max_recovery_attempts: usize,
    /// Difficulty tier calibrating escalation aggressiveness.
    #[serde(default)]
    pub difficulty: TaskDifficulty,
    /// When retry budget is exhausted or retries are unavailable, salvage valid prefix by
    /// stripping the trailing degenerate loop span / unclosed think tag.
    #[serde(default = "default_true")]
    pub salvage_on_exhaustion: bool,
}

fn default_true() -> bool {
    true
}
fn default_ngram_size() -> usize {
    6
}
fn default_ngram_repeat_threshold() -> usize {
    3
}
fn default_char_period_min_len() -> usize {
    16
}
fn default_max_recovery_attempts() -> usize {
    2
}

impl Default for AdaptiveRecoveryConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            detect_premature_reasoning_stop: true,
            detect_repetition_loops: true,
            ngram_size: default_ngram_size(),
            ngram_repeat_threshold: default_ngram_repeat_threshold(),
            char_period_min_len: default_char_period_min_len(),
            max_recovery_attempts: default_max_recovery_attempts(),
            difficulty: TaskDifficulty::Medium,
            salvage_on_exhaustion: true,
        }
    }
}

impl AdaptiveRecoveryConfig {
    /// Resolve process default config from `ENGINE_ADAPTIVE_RECOVERY` / `HANZO_ADAPTIVE_RECOVERY`.
    /// Defaults strictly to `enabled: false`.
    pub fn from_env() -> Self {
        let enabled = crate::utils::engine_env_bool(
            ENGINE_ADAPTIVE_RECOVERY_ENV,
            HANZO_ADAPTIVE_RECOVERY_ENV,
            false,
        );
        Self {
            enabled,
            ..Self::default()
        }
    }

    /// Construct an explicitly enabled recovery config with safe defaults.
    pub fn enabled_default() -> Self {
        Self {
            enabled: true,
            ..Self::default()
        }
    }
}

/// Reason a premature reasoning termination was detected.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PrematureStopKind {
    UnclosedThinkTag,
    UnclosedChannelTag,
    EmptyAnswerAfterReasoning,
    EmptyAnswerAtLengthLimit,
}

/// Finding emitted by [`detect_premature_reasoning_stop`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrematureStopFinding {
    pub kind: PrematureStopKind,
    pub detail: String,
    /// Extracted partial reasoning text when available for continuation/closing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_excerpt: Option<String>,
}

/// Kind of deterministic repetition loop detected.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RepetitionLoopKind {
    WordNgramStall,
    LineRepeatStall,
    AlternatingOscillation,
    PeriodicCharStall,
}

/// Finding emitted by [`detect_ngram_repetition_loop`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RepetitionLoopFinding {
    pub kind: RepetitionLoopKind,
    /// Guaranteed UTF-8 char-boundary byte offset where the degenerate repetition begins.
    pub loop_start_byte: usize,
    pub repeat_count: usize,
    pub sample: String,
}

/// Unified recovery trigger.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "trigger_type", rename_all = "snake_case")]
pub enum RecoveryTrigger {
    PrematureReasoningStop(PrematureStopFinding),
    RepetitionLoop(RepetitionLoopFinding),
}

/// Bounded recovery directive returned when a retry is warranted within [`ImmutableSafetyBoundary`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecoveryDirective {
    pub attempt: usize,
    pub trigger: RecoveryTrigger,
    /// Switch reasoning model to direct answer mode (skip/close chain-of-thought).
    pub direct_mode: bool,
    /// Force closing an open `<think>` block (`</think>\n\n`) before emitting the answer.
    pub force_close_think: bool,
    /// Bounded presence penalty clamped to `<= ImmutableSafetyBoundary::max_recovery_presence_penalty`.
    pub presence_penalty: f32,
    /// Bounded token-budget multiplier clamped to `<= ImmutableSafetyBoundary::max_recovery_budget_multiplier`.
    pub budget_multiplier: f64,
    /// Recommended `max_tokens` for the bounded recovery attempt (when base was provided).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recommended_max_tokens: Option<usize>,
    /// Deterministic assistant prefix/hint to recover cleanly into a final answer.
    pub recovery_hint: String,
}

/// Telemetry report emitted whenever adaptive recovery intervened.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecoveryReport {
    pub triggered: bool,
    pub attempts_executed: usize,
    pub salvaged: bool,
    pub triggers: Vec<RecoveryTrigger>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_directive: Option<RecoveryDirective>,
}

/// Decision produced for a single completion inspection step.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum CompletionRecoveryDecision {
    /// Recovery disabled or output clean — zero mutation.
    Passthrough,
    /// Issue detected and retry budget remains — execute bounded retry using directive.
    Retry(RecoveryDirective),
    /// Retry budget exhausted — deterministic salvage output preserving valid prefix.
    Salvaged {
        cleaned_content: String,
        trigger: RecoveryTrigger,
    },
}

/// Deterministic detection of premature reasoning termination:
/// - Unclosed `<think>` without `</think>`
/// - Unclosed `<|channel>` without `<channel|>`
/// - Empty/whitespace-only user-visible `content` when `reasoning` is non-empty
/// - Empty `content` when `finish_reason == Some("length")`
pub fn detect_premature_reasoning_stop(
    content: Option<&str>,
    reasoning: Option<&str>,
    finish_reason: Option<&str>,
) -> Option<PrematureStopFinding> {
    let raw_content = content.unwrap_or("");
    let trimmed_content = raw_content.trim();
    let trimmed_reasoning = reasoning.unwrap_or("").trim();

    // 1. Check raw content for unclosed `<think>` tag.
    if let Some(last_open) = raw_content.rfind(THINK_OPEN_TAG) {
        let after_open = &raw_content[last_open + THINK_OPEN_TAG.len()..];
        if !after_open.contains(THINK_CLOSE_TAG) {
            return Some(PrematureStopFinding {
                kind: PrematureStopKind::UnclosedThinkTag,
                detail:
                    "completion terminated with unclosed <think> block and no </think> close tag"
                        .to_string(),
                reasoning_excerpt: Some(truncate_utf8(after_open.trim(), 240)),
            });
        }
    }

    // 2. Check raw content for unclosed Gemma `<|channel>` tag.
    if let Some(last_open) = raw_content.rfind(CHANNEL_OPEN_TAG) {
        let after_open = &raw_content[last_open + CHANNEL_OPEN_TAG.len()..];
        if !after_open.contains(CHANNEL_CLOSE_TAG) {
            return Some(PrematureStopFinding {
                kind: PrematureStopKind::UnclosedChannelTag,
                detail: "completion terminated with unclosed <|channel> reasoning block"
                    .to_string(),
                reasoning_excerpt: Some(truncate_utf8(after_open.trim(), 240)),
            });
        }
    }

    // 3. Separated reasoning present, but user-visible answer content is completely empty.
    if trimmed_content.is_empty() && !trimmed_reasoning.is_empty() {
        return Some(PrematureStopFinding {
            kind: PrematureStopKind::EmptyAnswerAfterReasoning,
            detail: format!(
                "completion produced {} chars of reasoning but empty final answer (finish_reason={})",
                trimmed_reasoning.len(),
                finish_reason.unwrap_or("unknown")
            ),
            reasoning_excerpt: Some(truncate_utf8(trimmed_reasoning, 240)),
        });
    }

    // 4. Empty content at length cutoff.
    if trimmed_content.is_empty() && finish_reason == Some("length") {
        return Some(PrematureStopFinding {
            kind: PrematureStopKind::EmptyAnswerAtLengthLimit,
            detail: "completion hit max_tokens length limit with empty content".to_string(),
            reasoning_excerpt: None,
        });
    }

    None
}

/// Deterministic detection of repetition loops & stalls in generated text:
/// 1. Word/token n-gram consecutive or high-frequency sliding-window repetition
/// 2. Consecutive identical non-empty line repetition
/// 3. A-B-A-B alternating line oscillation
/// 4. Periodic character-span repetition (catches no-space / symbol / CJK loops)
///
/// Always returns a valid UTF-8 character boundary in `loop_start_byte`.
pub fn detect_ngram_repetition_loop(
    text: &str,
    ngram_size: usize,
    repeat_threshold: usize,
    char_period_min_len: usize,
) -> Option<RepetitionLoopFinding> {
    if text.is_empty() {
        return None;
    }
    let n = ngram_size.max(2);
    let threshold = repeat_threshold.max(2);

    // 1. Word/token n-gram stall detection (exact token spans with byte offsets).
    let tokens = tokenize_with_byte_offsets(text);
    if tokens.len() >= n * threshold {
        // 1a. Check immediate contiguous period-k repetition at the tail (fast, exact).
        // If the same n-gram occurs >= threshold times within a compact sliding window, trigger.
        let mut counts: HashMap<String, (usize, usize)> = HashMap::new();
        for start in 0..=tokens.len() - n {
            let mut key = String::new();
            for j in 0..n {
                if j > 0 {
                    key.push(' ');
                }
                key.push_str(&tokens[start + j].norm);
            }
            let entry = counts
                .entry(key.clone())
                .or_insert((0usize, tokens[start].start));
            entry.0 += 1;
            if entry.0 >= threshold {
                // Keep the first occurrence intact; loop starts at the second occurrence.
                let second_start =
                    find_second_ngram_occurrence(&tokens, n, &key).unwrap_or(entry.1);
                return Some(RepetitionLoopFinding {
                    kind: RepetitionLoopKind::WordNgramStall,
                    loop_start_byte: second_start,
                    repeat_count: entry.0,
                    sample: truncate_utf8(&key, 96),
                });
            }
        }
    }

    // 2. Exact consecutive line repetition & A-B-A-B line oscillation.
    let lines = split_nonempty_lines_with_offsets(text);
    if lines.len() >= threshold {
        let mut run = 1usize;
        for i in 1..lines.len() {
            if lines[i].norm == lines[i - 1].norm && lines[i].norm.len() >= 6 {
                run += 1;
                if run >= threshold {
                    let first_repeat_idx = i + 1 - run + 1;
                    return Some(RepetitionLoopFinding {
                        kind: RepetitionLoopKind::LineRepeatStall,
                        loop_start_byte: lines[first_repeat_idx].start,
                        repeat_count: run,
                        sample: truncate_utf8(&lines[i].norm, 96),
                    });
                }
            } else {
                run = 1;
            }
        }
    }
    if lines.len() >= 4 {
        for i in 0..=lines.len() - 4 {
            let a1 = &lines[i].norm;
            let b1 = &lines[i + 1].norm;
            let a2 = &lines[i + 2].norm;
            let b2 = &lines[i + 3].norm;
            if a1.len() >= 6 && b1.len() >= 6 && a1 == a2 && b1 == b2 && a1 != b1 {
                return Some(RepetitionLoopFinding {
                    kind: RepetitionLoopKind::AlternatingOscillation,
                    loop_start_byte: lines[i + 2].start,
                    repeat_count: 2,
                    sample: truncate_utf8(&format!("{a1} <-> {b1}"), 96),
                });
            }
        }
    }

    // 3. Periodic trailing character-span loop (handles no-space / symbol / CJK stalls).
    let min_period = char_period_min_len.max(4);
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    if chars.len() >= min_period * threshold {
        let max_period = (chars.len() / threshold).min(128);
        for period in min_period..=max_period {
            let tail_start = chars.len() - period * threshold;
            let unit_start_byte = chars[tail_start].0;
            let unit_end_byte = chars[tail_start + period].0;
            let unit = &text[unit_start_byte..unit_end_byte];
            let mut all_match = true;
            for rep in 1..threshold {
                let s = chars[tail_start + rep * period].0;
                let e = if tail_start + (rep + 1) * period < chars.len() {
                    chars[tail_start + (rep + 1) * period].0
                } else {
                    text.len()
                };
                if &text[s..e] != unit {
                    all_match = false;
                    break;
                }
            }
            if all_match {
                return Some(RepetitionLoopFinding {
                    kind: RepetitionLoopKind::PeriodicCharStall,
                    loop_start_byte: unit_end_byte,
                    repeat_count: threshold,
                    sample: truncate_utf8(unit.trim(), 96),
                });
            }
        }
    }

    None
}

/// Deterministic salvage helper: strips a detected repetition tail or closes/extracts an
/// unclosed `<think>` block without corrupting valid prefix text.
pub fn salvage_text(
    content: Option<&str>,
    reasoning: Option<&str>,
    trigger: &RecoveryTrigger,
) -> String {
    match trigger {
        RecoveryTrigger::RepetitionLoop(finding) => {
            let raw = content.unwrap_or("");
            let cut = finding.loop_start_byte.min(raw.len());
            let safe_cut = floor_char_boundary(raw, cut);
            raw[..safe_cut].trim_end().to_string()
        }
        RecoveryTrigger::PrematureReasoningStop(finding) => {
            let raw = content.unwrap_or("");
            match finding.kind {
                PrematureStopKind::UnclosedThinkTag => {
                    if let Some(idx) = raw.rfind(THINK_OPEN_TAG) {
                        let before = raw[..idx].trim();
                        let inside = raw[idx + THINK_OPEN_TAG.len()..].trim();
                        if !before.is_empty() {
                            before.to_string()
                        } else {
                            extract_last_conclusion_sentence(inside)
                        }
                    } else {
                        raw.trim().to_string()
                    }
                }
                PrematureStopKind::UnclosedChannelTag => {
                    if let Some(idx) = raw.rfind(CHANNEL_OPEN_TAG) {
                        let before = raw[..idx].trim();
                        let inside = raw[idx + CHANNEL_OPEN_TAG.len()..].trim();
                        if !before.is_empty() {
                            before.to_string()
                        } else {
                            extract_last_conclusion_sentence(inside)
                        }
                    } else {
                        raw.trim().to_string()
                    }
                }
                PrematureStopKind::EmptyAnswerAfterReasoning => {
                    extract_last_conclusion_sentence(reasoning.unwrap_or("").trim())
                }
                PrematureStopKind::EmptyAnswerAtLengthLimit => raw.trim().to_string(),
            }
        }
    }
}

/// Deterministic Adaptive Recovery Hook for completions and inference pipelines.
#[derive(Debug, Clone)]
pub struct AdaptiveRecoveryHook {
    config: AdaptiveRecoveryConfig,
    boundary: ImmutableSafetyBoundary,
}

impl Default for AdaptiveRecoveryHook {
    fn default() -> Self {
        Self::new(AdaptiveRecoveryConfig::default())
    }
}

impl AdaptiveRecoveryHook {
    pub fn new(config: AdaptiveRecoveryConfig) -> Self {
        Self {
            config,
            boundary: ImmutableSafetyBoundary::default(),
        }
    }

    pub fn from_env() -> Self {
        Self::new(AdaptiveRecoveryConfig::from_env())
    }

    pub fn with_boundary(
        config: AdaptiveRecoveryConfig,
        boundary: ImmutableSafetyBoundary,
    ) -> Self {
        Self { config, boundary }
    }

    pub fn is_enabled(&self) -> bool {
        self.config.enabled
    }

    pub fn config(&self) -> &AdaptiveRecoveryConfig {
        &self.config
    }

    /// Inspect a completion output and decide whether to passthrough, execute a bounded retry,
    /// or salvage the valid prefix.
    ///
    /// When `config.enabled == false`, ALWAYS returns [`CompletionRecoveryDecision::Passthrough`].
    pub fn evaluate_completion(
        &self,
        content: Option<&str>,
        reasoning: Option<&str>,
        finish_reason: Option<&str>,
        attempt: usize,
        base_max_tokens: Option<usize>,
    ) -> CompletionRecoveryDecision {
        if !self.config.enabled {
            return CompletionRecoveryDecision::Passthrough;
        }

        let trigger = self.detect_trigger(content, reasoning, finish_reason);
        let Some(trigger) = trigger else {
            return CompletionRecoveryDecision::Passthrough;
        };

        let (_, _, bounded_max_attempts) =
            self.boundary
                .clamp_recovery_params(0.0, 1.0, self.config.max_recovery_attempts);

        if attempt < bounded_max_attempts {
            let directive = self.build_directive(attempt + 1, trigger, base_max_tokens);
            CompletionRecoveryDecision::Retry(directive)
        } else if self.config.salvage_on_exhaustion {
            let cleaned_content = salvage_text(content, reasoning, &trigger);
            CompletionRecoveryDecision::Salvaged {
                cleaned_content,
                trigger,
            }
        } else {
            CompletionRecoveryDecision::Passthrough
        }
    }

    fn detect_trigger(
        &self,
        content: Option<&str>,
        reasoning: Option<&str>,
        finish_reason: Option<&str>,
    ) -> Option<RecoveryTrigger> {
        if self.config.detect_premature_reasoning_stop {
            if let Some(finding) =
                detect_premature_reasoning_stop(content, reasoning, finish_reason)
            {
                return Some(RecoveryTrigger::PrematureReasoningStop(finding));
            }
        }
        if self.config.detect_repetition_loops {
            if let Some(c) = content {
                if let Some(finding) = detect_ngram_repetition_loop(
                    c,
                    self.config.ngram_size,
                    self.config.ngram_repeat_threshold,
                    self.config.char_period_min_len,
                ) {
                    return Some(RecoveryTrigger::RepetitionLoop(finding));
                }
            }
            if let Some(r) = reasoning {
                if let Some(finding) = detect_ngram_repetition_loop(
                    r,
                    self.config.ngram_size,
                    self.config.ngram_repeat_threshold,
                    self.config.char_period_min_len,
                ) {
                    return Some(RecoveryTrigger::RepetitionLoop(finding));
                }
            }
        }
        None
    }

    fn build_directive(
        &self,
        next_attempt: usize,
        trigger: RecoveryTrigger,
        base_max_tokens: Option<usize>,
    ) -> RecoveryDirective {
        let base_idx = next_attempt.saturating_sub(1).min(PENALTY_LADDER.len() - 1);
        let escalated_idx = if matches!(
            self.config.difficulty,
            TaskDifficulty::Hard | TaskDifficulty::Expert
        ) && base_idx == 0
        {
            1
        } else {
            base_idx
        };

        let (presence_penalty, budget_multiplier, _) = self.boundary.clamp_recovery_params(
            PENALTY_LADDER[escalated_idx],
            MULTIPLIER_LADDER[escalated_idx],
            self.config.max_recovery_attempts,
        );

        let force_close_think = matches!(trigger, RecoveryTrigger::PrematureReasoningStop(_));
        let recommended_max_tokens = base_max_tokens
            .map(|base| ((base as f64) * budget_multiplier).round().max(base as f64) as usize);

        let recovery_hint = if force_close_think {
            "Conclude reasoning immediately and provide the concise final answer directly."
                .to_string()
        } else {
            "Avoid repeating previous phrases; continue directly with the concise final answer."
                .to_string()
        };

        RecoveryDirective {
            attempt: next_attempt,
            trigger,
            direct_mode: true,
            force_close_think,
            presence_penalty,
            budget_multiplier,
            recommended_max_tokens,
            recovery_hint,
        }
    }

    /// Execute a served non-streaming chat completion with bounded deterministic adaptive recovery.
    ///
    /// **Bit-identical guarantee**: when `self.config.enabled == false`, calls `run_attempt(None)`
    /// exactly ONCE and returns the exact response without any inspection or mutation.
    pub async fn execute_completion_with_recovery<F, Fut, E>(
        &self,
        base_max_tokens: Option<usize>,
        mut run_attempt: F,
    ) -> Result<(ChatCompletionResponse, Option<RecoveryReport>), E>
    where
        F: FnMut(Option<RecoveryDirective>) -> Fut,
        Fut: Future<Output = Result<ChatCompletionResponse, E>>,
    {
        if !self.config.enabled {
            let resp = run_attempt(None).await?;
            return Ok((resp, None));
        }

        let mut current = run_attempt(None).await?;
        let mut triggers = Vec::new();
        let mut last_directive: Option<RecoveryDirective> = None;
        let mut attempt = 0usize;

        loop {
            let (content, reasoning, finish_reason) = extract_choice_fields(&current);
            match self.evaluate_completion(
                content.as_deref(),
                reasoning.as_deref(),
                finish_reason.as_deref(),
                attempt,
                base_max_tokens,
            ) {
                CompletionRecoveryDecision::Passthrough => {
                    let report = if triggers.is_empty() {
                        None
                    } else {
                        Some(RecoveryReport {
                            triggered: true,
                            attempts_executed: attempt,
                            salvaged: false,
                            triggers,
                            last_directive,
                        })
                    };
                    return Ok((current, report));
                }
                CompletionRecoveryDecision::Retry(directive) => {
                    triggers.push(directive.trigger.clone());
                    last_directive = Some(directive.clone());
                    attempt += 1;
                    current = run_attempt(Some(directive)).await?;
                }
                CompletionRecoveryDecision::Salvaged {
                    cleaned_content,
                    trigger,
                } => {
                    triggers.push(trigger);
                    if let Some(choice) = current.choices.first_mut() {
                        choice.message.content = Some(cleaned_content);
                    }
                    return Ok((
                        current,
                        Some(RecoveryReport {
                            triggered: true,
                            attempts_executed: attempt,
                            salvaged: true,
                            triggers,
                            last_directive,
                        }),
                    ));
                }
            }
        }
    }
}

/// Action returned by [`StreamRecoveryState::on_text_delta`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamRecoveryAction {
    /// Recovery disabled or stream healthy — emit original chunk bytes verbatim.
    PassThrough,
    /// Repetition loop detected mid-stream — emit only `safe_delta` (prefix before loop) and
    /// terminate further emission for this degenerate loop.
    TruncateAndStop {
        safe_delta: String,
        finding: RepetitionLoopFinding,
    },
    /// Stream already halted due to an earlier loop; suppress further trailing loop chunks.
    AlreadyStopped,
}

/// Incremental deterministic recovery state for streaming inference outputs.
///
/// When `config.enabled == false`, holds zero accumulated state and ALWAYS returns
/// [`StreamRecoveryAction::PassThrough`] (100% bit-identical to recovery-off).
#[derive(Debug, Clone)]
pub struct StreamRecoveryState {
    config: AdaptiveRecoveryConfig,
    accumulated_content: String,
    accumulated_reasoning: String,
    stopped_due_to_loop: bool,
    last_loop: Option<RepetitionLoopFinding>,
}

impl StreamRecoveryState {
    pub fn new(config: AdaptiveRecoveryConfig) -> Self {
        Self {
            config,
            accumulated_content: String::new(),
            accumulated_reasoning: String::new(),
            stopped_due_to_loop: false,
            last_loop: None,
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.config.enabled
    }

    pub fn stopped_due_to_loop(&self) -> bool {
        self.stopped_due_to_loop
    }

    pub fn last_loop(&self) -> Option<&RepetitionLoopFinding> {
        self.last_loop.as_ref()
    }

    /// Observe an incremental content delta on an active stream.
    pub fn on_content_delta(&mut self, delta: &str) -> StreamRecoveryAction {
        if !self.config.enabled {
            return StreamRecoveryAction::PassThrough;
        }
        if self.stopped_due_to_loop {
            return StreamRecoveryAction::AlreadyStopped;
        }
        if delta.is_empty() {
            return StreamRecoveryAction::PassThrough;
        }

        let prev_len = self.accumulated_content.len();
        self.accumulated_content.push_str(delta);

        if self.config.detect_repetition_loops {
            if let Some(finding) = detect_ngram_repetition_loop(
                &self.accumulated_content,
                self.config.ngram_size,
                self.config.ngram_repeat_threshold,
                self.config.char_period_min_len,
            ) {
                self.stopped_due_to_loop = true;
                let safe_cut = floor_char_boundary(
                    &self.accumulated_content,
                    finding.loop_start_byte.min(self.accumulated_content.len()),
                );
                let safe_delta = if safe_cut > prev_len {
                    self.accumulated_content[prev_len..safe_cut].to_string()
                } else {
                    String::new()
                };
                self.last_loop = Some(finding.clone());
                return StreamRecoveryAction::TruncateAndStop {
                    safe_delta,
                    finding,
                };
            }
        }
        StreamRecoveryAction::PassThrough
    }

    /// Observe an incremental reasoning delta on an active stream.
    pub fn on_reasoning_delta(&mut self, delta: &str) -> StreamRecoveryAction {
        if !self.config.enabled {
            return StreamRecoveryAction::PassThrough;
        }
        if self.stopped_due_to_loop {
            return StreamRecoveryAction::AlreadyStopped;
        }
        if delta.is_empty() {
            return StreamRecoveryAction::PassThrough;
        }
        let prev_len = self.accumulated_reasoning.len();
        self.accumulated_reasoning.push_str(delta);
        if self.config.detect_repetition_loops {
            if let Some(finding) = detect_ngram_repetition_loop(
                &self.accumulated_reasoning,
                self.config.ngram_size,
                self.config.ngram_repeat_threshold,
                self.config.char_period_min_len,
            ) {
                self.stopped_due_to_loop = true;
                let safe_cut = floor_char_boundary(
                    &self.accumulated_reasoning,
                    finding
                        .loop_start_byte
                        .min(self.accumulated_reasoning.len()),
                );
                let safe_delta = if safe_cut > prev_len {
                    self.accumulated_reasoning[prev_len..safe_cut].to_string()
                } else {
                    String::new()
                };
                self.last_loop = Some(finding.clone());
                return StreamRecoveryAction::TruncateAndStop {
                    safe_delta,
                    finding,
                };
            }
        }
        StreamRecoveryAction::PassThrough
    }

    /// Finalize stream inspection at EOS/finish_reason.
    /// Returns `None` whenever recovery is disabled or stream ended cleanly.
    pub fn on_stream_end(&self, finish_reason: Option<&str>) -> Option<RecoveryTrigger> {
        if !self.config.enabled {
            return None;
        }
        if let Some(ref loop_finding) = self.last_loop {
            return Some(RecoveryTrigger::RepetitionLoop(loop_finding.clone()));
        }
        if self.config.detect_premature_reasoning_stop {
            if let Some(finding) = detect_premature_reasoning_stop(
                Some(&self.accumulated_content),
                (!self.accumulated_reasoning.is_empty())
                    .then_some(self.accumulated_reasoning.as_str()),
                finish_reason,
            ) {
                return Some(RecoveryTrigger::PrematureReasoningStop(finding));
            }
        }
        None
    }
}

struct TokenSpan {
    norm: String,
    start: usize,
}

fn tokenize_with_byte_offsets(text: &str) -> Vec<TokenSpan> {
    let mut out = Vec::new();
    let mut in_tok = false;
    let mut tok_start = 0usize;
    for (idx, ch) in text.char_indices() {
        let is_sep = ch.is_whitespace();
        if !is_sep && !in_tok {
            in_tok = true;
            tok_start = idx;
        } else if is_sep && in_tok {
            let norm = normalize_token(&text[tok_start..idx]);
            if !norm.is_empty() {
                out.push(TokenSpan {
                    norm,
                    start: tok_start,
                });
            }
            in_tok = false;
        }
    }
    if in_tok {
        let norm = normalize_token(&text[tok_start..]);
        if !norm.is_empty() {
            out.push(TokenSpan {
                norm,
                start: tok_start,
            });
        }
    }
    out
}

fn normalize_token(tok: &str) -> String {
    tok.trim_matches(|c: char| !c.is_alphanumeric() && c != '_' && c != '-')
        .to_ascii_lowercase()
}

fn find_second_ngram_occurrence(tokens: &[TokenSpan], n: usize, target_key: &str) -> Option<usize> {
    let mut seen = 0usize;
    for start in 0..=tokens.len().saturating_sub(n) {
        let mut key = String::new();
        for j in 0..n {
            if j > 0 {
                key.push(' ');
            }
            key.push_str(&tokens[start + j].norm);
        }
        if key == target_key {
            seen += 1;
            if seen == 2 {
                return Some(tokens[start].start);
            }
        }
    }
    None
}

struct LineSpan {
    norm: String,
    start: usize,
}

fn split_nonempty_lines_with_offsets(text: &str) -> Vec<LineSpan> {
    let mut out = Vec::new();
    let mut offset = 0usize;
    for raw_line in text.split_inclusive('\n') {
        let norm = raw_line.trim().to_ascii_lowercase();
        if !norm.is_empty() {
            out.push(LineSpan {
                norm,
                start: offset,
            });
        }
        offset += raw_line.len();
    }
    if offset < text.len() {
        let norm = text[offset..].trim().to_ascii_lowercase();
        if !norm.is_empty() {
            out.push(LineSpan {
                norm,
                start: offset,
            });
        }
    }
    out
}

fn extract_choice_fields(
    resp: &ChatCompletionResponse,
) -> (Option<String>, Option<String>, Option<String>) {
    let Some(choice) = resp.choices.first() else {
        return (None, None, None);
    };
    (
        choice.message.content.clone(),
        choice.message.reasoning_content.clone(),
        Some(choice.finish_reason.clone()),
    )
}

fn extract_last_conclusion_sentence(reasoning: &str) -> String {
    let trimmed = reasoning.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    trimmed
        .lines()
        .rev()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .unwrap_or(trimmed)
        .to_string()
}

fn floor_char_boundary(s: &str, mut idx: usize) -> usize {
    if idx >= s.len() {
        return s.len();
    }
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn truncate_utf8(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        s.to_string()
    } else {
        let cut = floor_char_boundary(s, max_bytes);
        s[..cut].to_string()
    }
}
