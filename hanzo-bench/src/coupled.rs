//! Coupled long-context prefill-and-decode benchmark + QSA boundary sweep + Track 5 telemetry.
//!
//! Unlike standalone short-prompt `tg128` runs (which prompt with `"Rust"` and never cross the
//! Zen 7 QSA sparse boundary `W = 512*4 + 4 - 1 = 2051`), every shape here prefills `n_prompt`
//! deterministic tokens and immediately decodes `n_gen` tokens on the **same live sequence**,
//! recording TTFT, prefill tok/s, sustained decode tok/s, p50/p95/p99 ITL, graph replay %,
//! eager fallback counts by reason, MoE fused dispatch counts, QSA sparse tokens & GPU->CPU
//! syncs, peak unified RSS, context-dependent slowdown, host-contention status, and exact
//! greedy output SHA-256.

use std::path::PathBuf;
use std::time::Instant;

use anyhow::Result;
use hanzo_engine::zen7_telemetry::{self, Zen7PerfSnapshot};
use hanzo_engine::{
    Constraint, Hanzo, NormalRequest, Request, RequestMessage, Response, SamplingParams,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tokio::sync::mpsc::channel;

use crate::measure::BACKEND;

/// One coupled prefill-then-decode shape on a single live sequence.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CoupledShape {
    pub label: String,
    pub n_prompt: usize,
    pub n_gen: usize,
}

/// Standard coupled prefill-and-decode shapes spanning interactive -> long-horizon agent workloads.
pub fn agent_coupled_preset() -> Vec<CoupledShape> {
    vec![
        CoupledShape {
            label: "interactive".into(),
            n_prompt: 512,
            n_gen: 256,
        },
        CoupledShape {
            label: "typical_agent".into(),
            n_prompt: 4_096,
            n_gen: 512,
        },
        CoupledShape {
            label: "coding_agent".into(),
            n_prompt: 10_537,
            n_gen: 512,
        },
        CoupledShape {
            label: "repository_analysis".into(),
            n_prompt: 32_768,
            n_gen: 1_024,
        },
        CoupledShape {
            label: "long_horizon_agent".into(),
            n_prompt: 131_072,
            n_gen: 1_024,
        },
    ]
}

/// QSA boundary prefill sweep covering `W = 512*4 + 4 - 1 = 2051`, first sparse position `2052`,
/// and long-context sparse prefill geometries (`4617`, `10537`, `32768`, `131072`).
pub fn qsa_boundary_preset() -> Vec<CoupledShape> {
    vec![
        CoupledShape {
            label: "qsa_512_short_dense".into(),
            n_prompt: 512,
            n_gen: 1,
        },
        CoupledShape {
            label: "qsa_2048_dense".into(),
            n_prompt: 2_048,
            n_gen: 1,
        },
        CoupledShape {
            label: "qsa_2051_exact_boundary".into(),
            n_prompt: 2_051,
            n_gen: 1,
        },
        CoupledShape {
            label: "qsa_2052_first_sparse".into(),
            n_prompt: 2_052,
            n_gen: 1,
        },
        CoupledShape {
            label: "qsa_4617_sparse".into(),
            n_prompt: 4_617,
            n_gen: 1,
        },
        CoupledShape {
            label: "qsa_10537_long_parity".into(),
            n_prompt: 10_537,
            n_gen: 1,
        },
        CoupledShape {
            label: "qsa_32768_sustained_sparse".into(),
            n_prompt: 32_768,
            n_gen: 1,
        },
        CoupledShape {
            label: "qsa_131072_long_scale".into(),
            n_prompt: 131_072,
            n_gen: 1,
        },
    ]
}

/// Configuration for a coupled benchmark run.
#[derive(Clone, Debug)]
pub struct CoupledSpec {
    pub model_id: String,
    pub shapes: Vec<CoupledShape>,
    pub repetitions: usize,
    /// Optional model/adapter SKU routed via `NormalRequest.model_id` (supports `+`-delimited
    /// `DeltaStack` SKUs such as `"zen7-coder+project-alpha"`).
    pub adapter_sku: Option<String>,
    /// Optional memory namespaces for PLE overlay benchmarking.
    pub memory_namespaces: Option<Vec<String>>,
    /// Skip shapes whose `n_prompt + n_gen` exceeds `max_context_admission`.
    pub max_context_admission: usize,
    /// Optional JSON output path for the complete raw receipt.
    pub json: Option<PathBuf>,
}

/// Raw measurement of one repetition of a coupled prefill-and-decode shape.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CoupledRep {
    pub rep: usize,
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub ttft_ms: f64,
    pub prefill_tok_per_s: f64,
    pub decode_tok_per_s: f64,
    pub e2e_ms: f64,
    pub itl_p50_ms: f64,
    pub itl_p95_ms: f64,
    pub itl_p99_ms: f64,
    pub decode_graph_replay_pct: f64,
    pub steady_state_graph_replay_pct: f64,
    pub peak_rss_mib: Option<f64>,
    pub loadavg_1m_start: Option<f64>,
    pub loadavg_1m_end: Option<f64>,
    pub host_contention_detected: bool,
    pub output_sha256: String,
    pub telemetry: Zen7PerfSnapshot,
}

/// Aggregated measurement for one coupled shape across all repetitions.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CoupledResult {
    pub shape: CoupledShape,
    pub skipped_admission: bool,
    pub skip_reason: Option<String>,
    pub mean_ttft_ms: f64,
    pub mean_prefill_tok_per_s: f64,
    pub mean_decode_tok_per_s: f64,
    pub mean_itl_p50_ms: f64,
    pub mean_itl_p95_ms: f64,
    pub mean_itl_p99_ms: f64,
    pub mean_graph_replay_pct: f64,
    pub mean_steady_state_graph_replay_pct: f64,
    pub context_slowdown_vs_shortest: Option<f64>,
    pub deterministic_output_match: bool,
    pub any_contention_detected: bool,
    pub reps: Vec<CoupledRep>,
}

/// Full JSON receipt emitted by [`run_coupled`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CoupledReport {
    pub engine_version: String,
    pub backend: String,
    pub model_id: String,
    pub adapter_sku: Option<String>,
    pub results: Vec<CoupledResult>,
}

/// Deterministic percentile helper over a sorted or unsorted slice of finite ms values.
pub fn percentile_ms(samples: &[f64], p: f64) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let mut sorted = samples.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let idx = ((p / 100.0) * (sorted.len() as f64 - 1.0)).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

/// Reads process peak resident set size (`VmHWM`) in MiB on Linux.
pub fn read_peak_rss_mib() -> Option<f64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            let kb: f64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb / 1024.0);
        }
    }
    None
}

/// Reads Linux 1-minute load average from `/proc/loadavg`.
pub fn read_loadavg_1m() -> Option<f64> {
    let content = std::fs::read_to_string("/proc/loadavg").ok()?;
    content.split_whitespace().next()?.parse().ok()
}

fn greedy_params(max_len: usize) -> SamplingParams {
    SamplingParams {
        max_len: Some(max_len),
        ..SamplingParams::deterministic()
    }
}

/// Generates a deterministic, non-trivial token stream of length `n` (matching `hanzo-bench`
/// `CompletionTokens` conventions so cross-runtime runs receive identical token IDs).
pub fn deterministic_prompt_tokens(n: usize, seed_offset: u32) -> Vec<u32> {
    (0..n)
        .map(|i| 10u32 + ((i as u32).wrapping_mul(37).wrapping_add(seed_offset) % 400))
        .collect()
}

async fn run_one_coupled_rep(
    hanzo: &Hanzo,
    shape: &CoupledShape,
    rep: usize,
    adapter_sku: Option<&str>,
    memory_namespaces: Option<&[String]>,
    unique_salt: String,
) -> Result<CoupledRep> {
    let sender = hanzo.get_sender(adapter_sku)?;
    let (tx, mut rx) = channel(16_384);
    let tokens = deterministic_prompt_tokens(shape.n_prompt, 17);
    let req = Request::Normal(Box::new(NormalRequest {
        id: hanzo.next_request_id(),
        messages: RequestMessage::CompletionTokens(tokens),
        sampling_params: greedy_params(shape.n_gen),
        response: tx,
        return_logprobs: false,
        is_streaming: true,
        constraint: Constraint::None,
        suffix: None,
        tools: None,
        tool_choice: None,
        logits_processors: None,
        return_raw_logits: false,
        web_search_options: None,
        enable_code_execution: false,
        code_execution_permission: None,
        code_execution_approval_notifier: None,
        agent_permission: None,
        agent_approval_handler: None,
        agent_approval_notifier: None,
        max_tool_rounds: None,
        tool_dispatch_url: None,
        model_id: adapter_sku.map(str::to_string),
        truncate_sequence: false,
        session_id: None,
        files: None,
        // Salt each repetition uniquely so prefix caching never hides prefill compute.
        cache_salt: Some(unique_salt),
        memory_namespaces: memory_namespaces.map(|ns| ns.to_vec()),
        memory_banks: None,
        passes: None,
        session_memory: None,
        latent_edit: None,
        inference_policy: None,
    }));

    let load_start = read_loadavg_1m();
    let before = zen7_telemetry::snapshot();
    let t_submit = Instant::now();
    sender
        .send(req)
        .await
        .map_err(|_| anyhow::anyhow!("engine receiver disconnected"))?;

    let mut first_tok_at: Option<Instant> = None;
    let mut prev_tok_at: Option<Instant> = None;
    let mut last_tok_at: Option<Instant> = None;
    let mut itl_ms: Vec<f64> = Vec::with_capacity(shape.n_gen);
    let mut streamed_toks = 0usize;
    let mut prompt_tokens = shape.n_prompt;
    let mut completion_tokens = 0usize;
    let mut out_text = String::new();

    loop {
        match rx.recv().await {
            Some(Response::CompletionChunk(chunk)) => {
                let now = Instant::now();
                if first_tok_at.is_none() {
                    first_tok_at = Some(now);
                } else if let Some(prev) = prev_tok_at {
                    itl_ms.push((now - prev).as_secs_f64() * 1e3);
                }
                prev_tok_at = Some(now);
                last_tok_at = Some(now);
                for choice in &chunk.choices {
                    out_text.push_str(&choice.text);
                }
                streamed_toks += chunk.choices.len().max(1);
            }
            Some(Response::CompletionDone(done)) => {
                prompt_tokens = done.usage.prompt_tokens;
                completion_tokens = done.usage.completion_tokens;
                break;
            }
            Some(Response::Done(done)) => {
                prompt_tokens = done.usage.prompt_tokens;
                completion_tokens = done.usage.completion_tokens;
                break;
            }
            Some(Response::CompletionModelError(e, _)) | Some(Response::ModelError(e, _)) => {
                anyhow::bail!("model error: {e}")
            }
            Some(Response::InternalError(e)) | Some(Response::ValidationError(e)) => {
                anyhow::bail!("engine error: {e}")
            }
            Some(_) => continue,
            None => break,
        }
    }

    let t_end = Instant::now();
    let after = zen7_telemetry::snapshot();
    let telemetry = after.delta_since(&before);
    let load_end = read_loadavg_1m();
    let peak_rss_mib = read_peak_rss_mib();

    let generated_tokens = if completion_tokens > 0 {
        completion_tokens
    } else {
        streamed_toks
    };
    let ttft_s = first_tok_at
        .map(|t| (t - t_submit).as_secs_f64())
        .unwrap_or_else(|| (t_end - t_submit).as_secs_f64());
    let ttft_ms = ttft_s * 1e3;
    let prefill_tok_per_s = if ttft_s > 0.0 {
        prompt_tokens as f64 / ttft_s
    } else {
        0.0
    };
    let decode_tok_per_s = match (first_tok_at, last_tok_at) {
        (Some(f), Some(l)) if generated_tokens > 1 && l > f => {
            (generated_tokens - 1) as f64 / (l - f).as_secs_f64()
        }
        _ => 0.0,
    };
    let e2e_ms = (t_end - t_submit).as_secs_f64() * 1e3;
    let cpus = std::thread::available_parallelism()
        .map(|n| n.get() as f64)
        .unwrap_or(16.0);
    // Flag host contention when 1-minute loadavg exceeds 75% of logical cores.
    let host_contention_detected = load_start.is_some_and(|l| l > 0.75 * cpus)
        || load_end.is_some_and(|l| l > 0.75 * cpus);

    let mut hasher = Sha256::new();
    hasher.update(out_text.as_bytes());
    let output_sha256 = format!("{:x}", hasher.finalize());

    Ok(CoupledRep {
        rep,
        prompt_tokens,
        generated_tokens,
        ttft_ms,
        prefill_tok_per_s,
        decode_tok_per_s,
        e2e_ms,
        itl_p50_ms: percentile_ms(&itl_ms, 50.0),
        itl_p95_ms: percentile_ms(&itl_ms, 95.0),
        itl_p99_ms: percentile_ms(&itl_ms, 99.0),
        decode_graph_replay_pct: telemetry.decode_graph_replay_pct(),
        steady_state_graph_replay_pct: telemetry.steady_state_graph_replay_pct(),
        peak_rss_mib,
        loadavg_1m_start: load_start,
        loadavg_1m_end: load_end,
        host_contention_detected,
        output_sha256,
        telemetry,
    })
}

/// Runs all coupled shapes (with 1 warmup per admitted shape, then `spec.repetitions` timed reps),
/// computes context-dependent decode slowdown vs the shortest admitted decode shape, and writes
/// the raw JSON receipt when `spec.json` is set.
pub async fn run_coupled(hanzo: &Hanzo, spec: &CoupledSpec) -> Result<CoupledReport> {
    let mut results = Vec::with_capacity(spec.shapes.len());
    let mut baseline_decode_tps: Option<f64> = None;

    for shape in &spec.shapes {
        let total = shape.n_prompt + shape.n_gen;
        if total > spec.max_context_admission {
            results.push(CoupledResult {
                shape: shape.clone(),
                skipped_admission: true,
                skip_reason: Some(format!(
                    "total tokens {total} exceeds admission limit {}",
                    spec.max_context_admission
                )),
                mean_ttft_ms: 0.0,
                mean_prefill_tok_per_s: 0.0,
                mean_decode_tok_per_s: 0.0,
                mean_itl_p50_ms: 0.0,
                mean_itl_p95_ms: 0.0,
                mean_itl_p99_ms: 0.0,
                mean_graph_replay_pct: 0.0,
                mean_steady_state_graph_replay_pct: 0.0,
                context_slowdown_vs_shortest: None,
                deterministic_output_match: true,
                any_contention_detected: false,
                reps: Vec::new(),
            });
            continue;
        }

        // Warmup once at this shape (distinct cache salt).
        let _ = run_one_coupled_rep(
            hanzo,
            shape,
            0,
            spec.adapter_sku.as_deref(),
            spec.memory_namespaces.as_deref(),
            format!("coupled-warmup-{}-{}", shape.label, shape.n_prompt),
        )
        .await?;

        let mut reps = Vec::with_capacity(spec.repetitions.max(1));
        for rep in 0..spec.repetitions.max(1) {
            let r = run_one_coupled_rep(
                hanzo,
                shape,
                rep,
                spec.adapter_sku.as_deref(),
                spec.memory_namespaces.as_deref(),
                format!("coupled-{}-{}-rep-{rep}", shape.label, shape.n_prompt),
            )
            .await?;
            reps.push(r);
        }

        let n = reps.len() as f64;
        let mean_ttft_ms = reps.iter().map(|r| r.ttft_ms).sum::<f64>() / n;
        let mean_prefill_tok_per_s = reps.iter().map(|r| r.prefill_tok_per_s).sum::<f64>() / n;
        let mean_decode_tok_per_s = reps.iter().map(|r| r.decode_tok_per_s).sum::<f64>() / n;
        let mean_itl_p50_ms = reps.iter().map(|r| r.itl_p50_ms).sum::<f64>() / n;
        let mean_itl_p95_ms = reps.iter().map(|r| r.itl_p95_ms).sum::<f64>() / n;
        let mean_itl_p99_ms = reps.iter().map(|r| r.itl_p99_ms).sum::<f64>() / n;
        let mean_graph_replay_pct = reps.iter().map(|r| r.decode_graph_replay_pct).sum::<f64>() / n;
        let mean_steady_state_graph_replay_pct = reps
            .iter()
            .map(|r| r.steady_state_graph_replay_pct)
            .sum::<f64>()
            / n;
        let first_sha = reps
            .first()
            .map(|r| r.output_sha256.as_str())
            .unwrap_or("");
        let deterministic_output_match = reps.iter().all(|r| r.output_sha256 == first_sha);
        let any_contention_detected = reps.iter().any(|r| r.host_contention_detected);

        if baseline_decode_tps.is_none() && mean_decode_tok_per_s > 0.0 {
            baseline_decode_tps = Some(mean_decode_tok_per_s);
        }
        let context_slowdown_vs_shortest = match (baseline_decode_tps, mean_decode_tok_per_s) {
            (Some(base), cur) if cur > 0.0 => Some(base / cur),
            _ => None,
        };

        results.push(CoupledResult {
            shape: shape.clone(),
            skipped_admission: false,
            skip_reason: None,
            mean_ttft_ms,
            mean_prefill_tok_per_s,
            mean_decode_tok_per_s,
            mean_itl_p50_ms,
            mean_itl_p95_ms,
            mean_itl_p99_ms,
            mean_graph_replay_pct,
            mean_steady_state_graph_replay_pct,
            context_slowdown_vs_shortest,
            deterministic_output_match,
            any_contention_detected,
            reps,
        });
    }

    let report = CoupledReport {
        engine_version: env!("CARGO_PKG_VERSION").into(),
        backend: BACKEND.into(),
        model_id: spec.model_id.clone(),
        adapter_sku: spec.adapter_sku.clone(),
        results,
    };
    if let Some(path) = &spec.json {
        std::fs::write(path, serde_json::to_string_pretty(&report)?)?;
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qsa_boundary_preset_covers_2051_and_2052_and_long_geometries() {
        let shapes = qsa_boundary_preset();
        let prompts: Vec<usize> = shapes.iter().map(|s| s.n_prompt).collect();
        assert_eq!(
            prompts,
            vec![512, 2048, 2051, 2052, 4617, 10537, 32768, 131072]
        );
    }

    #[test]
    fn agent_coupled_preset_covers_interactive_to_131k() {
        let shapes = agent_coupled_preset();
        let pairs: Vec<(usize, usize)> = shapes.iter().map(|s| (s.n_prompt, s.n_gen)).collect();
        assert_eq!(
            pairs,
            vec![
                (512, 256),
                (4096, 512),
                (10537, 512),
                (32768, 1024),
                (131072, 1024)
            ]
        );
    }

    #[test]
    fn percentile_ms_computes_exact_p50_p95_p99() {
        let vals: Vec<f64> = (1..=100).map(|x| x as f64).collect();
        assert!((percentile_ms(&vals, 50.0) - 50.5).abs() <= 1.0);
        assert!((percentile_ms(&vals, 95.0) - 95.0).abs() <= 1.0);
        assert!((percentile_ms(&vals, 99.0) - 99.0).abs() <= 1.0);
    }
}
