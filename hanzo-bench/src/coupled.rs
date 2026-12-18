//! Coupled long-context prefill-and-decode benchmark + QSA boundary sweep + Track 5 telemetry.
//!
//! Unlike standalone short-prompt `tg128` runs (which prompt with `"Rust"` and never cross the
//! Zen 7 QSA sparse boundary `W = 512*4 + 4 - 1 = 2051`), every shape here prefills `n_prompt`
//! deterministic tokens and immediately decodes `n_gen` tokens on the **same live sequence**,
//! recording TTFT, prefill tok/s, sustained decode tok/s, p50/p95/p99 ITL, graph replay %,
//! eager fallback counts by reason, MoE fused dispatch counts, QSA sparse tokens & GPU->CPU
//! syncs, process high-water RSS, context-dependent slowdown, host-contention status, and exact
//! greedy output SHA-256.

use std::path::PathBuf;
use std::time::Instant;

use anyhow::{ensure, Result};
use hanzo_engine::zen7_telemetry::sampled_tokens::{Sample, TokenTrace};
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
    /// Required cached prefix, included in n_prompt. Zero means a cold request.
    pub cached_prefix: usize,
}

/// Standard coupled prefill-and-decode shapes spanning interactive -> long-horizon agent workloads.
pub fn agent_coupled_preset() -> Vec<CoupledShape> {
    vec![
        CoupledShape {
            label: "interactive".into(),
            cached_prefix: 0,
            n_prompt: 512,
            n_gen: 256,
        },
        CoupledShape {
            label: "typical_agent".into(),
            cached_prefix: 0,
            n_prompt: 4_096,
            n_gen: 512,
        },
        CoupledShape {
            label: "coding_agent".into(),
            cached_prefix: 0,
            n_prompt: 10_537,
            n_gen: 512,
        },
        CoupledShape {
            label: "repository_analysis".into(),
            cached_prefix: 0,
            n_prompt: 32_768,
            n_gen: 1_024,
        },
        CoupledShape {
            label: "long_horizon_agent".into(),
            cached_prefix: 0,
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
            cached_prefix: 0,
            n_prompt: 512,
            n_gen: 1,
        },
        CoupledShape {
            label: "qsa_2048_dense".into(),
            cached_prefix: 0,
            n_prompt: 2_048,
            n_gen: 1,
        },
        CoupledShape {
            label: "qsa_2051_exact_boundary".into(),
            cached_prefix: 0,
            n_prompt: 2_051,
            n_gen: 1,
        },
        CoupledShape {
            label: "qsa_2052_first_sparse".into(),
            cached_prefix: 0,
            n_prompt: 2_052,
            n_gen: 1,
        },
        CoupledShape {
            label: "qsa_4617_sparse".into(),
            cached_prefix: 0,
            n_prompt: 4_617,
            n_gen: 1,
        },
        CoupledShape {
            label: "qsa_10537_long_parity".into(),
            cached_prefix: 0,
            n_prompt: 10_537,
            n_gen: 1,
        },
        CoupledShape {
            label: "qsa_32768_sustained_sparse".into(),
            cached_prefix: 0,
            n_prompt: 32_768,
            n_gen: 1,
        },
        CoupledShape {
            label: "qsa_131072_long_scale".into(),
            cached_prefix: 0,
            n_prompt: 131_072,
            n_gen: 1,
        },
        CoupledShape {
            label: "qsa_2048_at_offset_4096".into(),
            cached_prefix: 4096,
            n_prompt: 6144,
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
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct CoupledRep {
    pub rep: usize,
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub cached_prompt_tokens: usize,
    pub prompt_sha256: String,
    pub output_text_sha256: String,
    pub itl_ms: Vec<f64>,
    pub inter_token_times_valid: bool,
    pub contention_check_available: bool,
    pub engine_prefill_ms: Option<f64>,
    pub execution: Option<hanzo_engine::ExecutionUsageSummary>,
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
    /// Digest of the exact sampled token IDs, each encoded as a little-endian u32.
    pub output_sha256: String,
    pub telemetry: Zen7PerfSnapshot,
}

/// Aggregated measurement for one coupled shape across all repetitions.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CoupledResult {
    pub shape: CoupledShape,
    pub skipped_admission: bool,
    pub qualified: bool,
    pub accepted_reps: usize,
    pub warmup_output_sha256: Option<String>,
    pub skip_reason: Option<String>,
    pub mean_ttft_ms: f64,
    pub mean_prefill_tok_per_s: f64,
    pub mean_decode_tok_per_s: f64,
    pub mean_itl_p50_ms: f64,
    pub mean_itl_p95_ms: f64,
    pub mean_itl_p99_ms: f64,
    pub pooled_itl_p50_ms: f64,
    pub pooled_itl_p95_ms: f64,
    pub pooled_itl_p99_ms: f64,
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
    pub engine_revision: String,
    pub backend: String,
    pub model_id: String,
    pub adapter_sku: Option<String>,
    pub results: Vec<CoupledResult>,
    pub device: String,
    pub features: Vec<String>,
    pub sampler: String,
    pub max_context_admission: usize,
    pub memory_namespaces: Option<Vec<String>>,
    pub seed: Option<u64>,
    pub tokenizer_sha256: Option<String>,
    pub checkpoint_sha256: Vec<String>,
    pub reference_match: Option<bool>,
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

/// Reads the process high-water RSS. This excludes some GPU allocations and is
/// not a measure of peak device or system-wide unified memory.
#[cfg(target_os = "macos")]
pub fn read_peak_rss_mib() -> Option<f64> {
    let mut usage = std::mem::MaybeUninit::<libc::rusage>::uninit();
    // SAFETY: getrusage initializes this output buffer on success.
    if unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) } != 0 {
        return None;
    }
    Some(unsafe { usage.assume_init() }.ru_maxrss as f64 / (1024.0 * 1024.0))
}

/// Reads process peak resident set size (`VmHWM`) in MiB on Linux.
#[cfg(not(target_os = "macos"))]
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

/// Reads the system one-minute load average.
pub fn read_loadavg_1m() -> Option<f64> {
    #[cfg(target_os = "macos")]
    {
        let mut load = 0.0;
        // SAFETY: getloadavg writes a single double into the provided slot.
        return (unsafe { libc::getloadavg(&mut load, 1) } == 1).then_some(load);
    }
    #[cfg(not(target_os = "macos"))]
    std::fs::read_to_string("/proc/loadavg")
        .ok()?
        .split_whitespace()
        .next()?
        .parse()
        .ok()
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
        .map(|i| 1000u32 + ((i as u32).wrapping_mul(37).wrapping_add(seed_offset) % 8192))
        .collect()
}

fn token_hash(ids: impl IntoIterator<Item = u32>) -> String {
    let mut h = Sha256::new();
    for id in ids {
        h.update(id.to_le_bytes());
    }
    format!("{:x}", h.finalize())
}

fn validate_shape(shape: &CoupledShape) -> Result<usize> {
    ensure!(
        shape.n_prompt > shape.cached_prefix && shape.n_gen > 0,
        "expected a positive uncached prompt and generation"
    );
    shape
        .n_prompt
        .checked_add(shape.n_gen)
        .ok_or_else(|| anyhow::anyhow!("shape overflows context length"))
}

fn timing(submit: Instant, samples: &[Sample], expected: usize) -> Result<(f64, f64, Vec<f64>)> {
    ensure!(
        expected > 0 && samples.len() == expected,
        "expected {expected} sampled tokens, observed {}",
        samples.len()
    );
    let first = samples[0].at;
    let last = samples[expected - 1].at;
    ensure!(
        first > submit && (expected == 1 || last > first),
        "non-positive sample interval"
    );
    let itls = samples
        .windows(2)
        .map(|pair| {
            pair[1]
                .at
                .checked_duration_since(pair[0].at)
                .map(|d| d.as_secs_f64() * 1e3)
                .ok_or_else(|| anyhow::anyhow!("out-of-order sample"))
        })
        .collect::<Result<Vec<_>>>()?;
    let decode = if expected == 1 {
        0.0
    } else {
        (expected - 1) as f64 / (last - first).as_secs_f64()
    };
    Ok(((first - submit).as_secs_f64() * 1e3, decode, itls))
}

pub async fn run_one_coupled_rep(
    hanzo: &Hanzo,
    shape: &CoupledShape,
    rep: usize,
    adapter_sku: Option<&str>,
    memory_namespaces: Option<&[String]>,
    unique_salt: String,
) -> Result<CoupledRep> {
    validate_shape(shape)?;
    let tokens = deterministic_prompt_tokens(shape.n_prompt, 17);
    if shape.cached_prefix > 0 {
        // Prime the real prefix cache outside the timed region, with the same
        // cache salt, adapter and scope. A miss is recorded, never relabeled.
        let prime = CoupledShape {
            label: "prime".into(),
            n_prompt: shape.cached_prefix,
            n_gen: 1,
            cached_prefix: 0,
        };
        run_one_coupled_tokens(
            hanzo,
            &prime,
            0,
            adapter_sku,
            memory_namespaces,
            unique_salt.clone(),
            tokens[..shape.cached_prefix].to_vec(),
            None,
        )
        .await?;
    }
    run_one_coupled_tokens(
        hanzo,
        shape,
        rep,
        adapter_sku,
        memory_namespaces,
        unique_salt,
        tokens,
        None,
    )
    .await
}

/// Called by the learning benchmark for exact retrieval and parity probes.
/// Telemetry counters are process-wide. In concurrent runs, snapshot once for the entire group.
#[allow(clippy::too_many_arguments)]
pub async fn run_one_coupled_tokens(
    hanzo: &Hanzo,
    shape: &CoupledShape,
    rep: usize,
    adapter_sku: Option<&str>,
    memory_namespaces: Option<&[String]>,
    unique_salt: String,
    tokens: Vec<u32>,
    first_token: Option<tokio::sync::oneshot::Sender<()>>,
) -> Result<CoupledRep> {
    let total = validate_shape(shape)?;
    let config = hanzo.config(adapter_sku).map_err(anyhow::Error::msg)?;
    ensure!(
        config.context.is_none_or(|n| total <= n),
        "request exceeds engine context"
    );
    ensure!(
        tokens.len() == shape.n_prompt,
        "prompt token count does not match shape"
    );
    if let Some(vocab) = config.vocab_size {
        ensure!(
            tokens.iter().all(|&t| (t as usize) < vocab),
            "prompt contains invalid token id"
        );
    }
    let prompt_sha256 = token_hash(tokens.iter().copied());
    let sender = hanzo.get_sender(adapter_sku)?;
    let (tx, mut rx) = channel(256);
    let trace = TokenTrace::start_with_signal(&tx, shape.n_gen, first_token)?;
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
        delta_skus: Vec::new(),
        memory_namespaces: memory_namespaces.map(|ns| ns.to_vec()),
        passes: None,
    }));

    let load_start = read_loadavg_1m();
    let before = zen7_telemetry::snapshot();
    let t_submit = Instant::now();
    sender
        .send(req)
        .await
        .map_err(|_| anyhow::anyhow!("engine receiver disconnected"))?;

    let mut text_hash = Sha256::new();
    let usage = loop {
        match rx.recv().await {
            Some(Response::CompletionChunk(chunk)) => {
                ensure!(chunk.choices.len() == 1, "expected one completion choice");
                let choice = &chunk.choices[0];
                text_hash.update(choice.text.as_bytes());
                if let Some(reason) = choice.finish_reason.as_deref() {
                    ensure!(reason == "length", "unexpected finish reason {reason}");
                    break chunk
                        .usage
                        .ok_or_else(|| anyhow::anyhow!("terminal chunk has no usage"))?;
                }
                ensure!(chunk.usage.is_none(), "premature usage");
            }
            Some(Response::CompletionModelError(e, _)) | Some(Response::ModelError(e, _)) => {
                anyhow::bail!("model error: {e}")
            }
            Some(Response::InternalError(e)) | Some(Response::ValidationError(e)) => {
                anyhow::bail!("engine error: {e}")
            }
            Some(_) => anyhow::bail!("unexpected response to streaming completion"),
            None => anyhow::bail!("channel closed without terminal usage"),
        }
    };
    let t_end = Instant::now();
    let telemetry = zen7_telemetry::snapshot().delta_since(&before);
    let load_end = read_loadavg_1m();
    let peak_rss_mib = read_peak_rss_mib();
    let prompt_tokens = usage.prompt_tokens;
    let generated_tokens = usage.completion_tokens;
    ensure!(
        prompt_tokens == shape.n_prompt && generated_tokens == shape.n_gen,
        "expected pp{} tg{}, received pp{prompt_tokens} tg{generated_tokens}",
        shape.n_prompt,
        shape.n_gen
    );
    ensure!(
        usage.cached_prompt_tokens < prompt_tokens,
        "no uncached prefill"
    );
    let samples = trace.finish();
    let (ttft_ms, decode_tok_per_s, itl_ms) = timing(t_submit, &samples, generated_tokens)?;
    let engine_prefill_ms = samples[0]
        .step_start
        .filter(|t| *t >= t_submit && *t < samples[0].at)
        .map(|t| (samples[0].at - t).as_secs_f64() * 1e3);
    // Keep end-to-end TTFT independent of the engine's prompt-forward time.
    let prefill_tok_per_s = (prompt_tokens - usage.cached_prompt_tokens) as f64 * 1e3
        / engine_prefill_ms.unwrap_or(ttft_ms);
    let e2e_ms = (t_end - t_submit).as_secs_f64() * 1e3;
    let cpus = std::thread::available_parallelism()
        .ok()
        .map(|n| n.get() as f64);
    let contention_check_available = load_start.is_some() && load_end.is_some() && cpus.is_some();
    let host_contention_detected = cpus.is_some_and(|n| {
        load_start
            .into_iter()
            .chain(load_end)
            .any(|load| load > 0.75 * n)
    });
    let output_sha256 = token_hash(samples.iter().map(|s| s.token));

    Ok(CoupledRep {
        rep,
        prompt_tokens,
        generated_tokens,
        cached_prompt_tokens: usage.cached_prompt_tokens,
        execution: usage.execution,
        prompt_sha256,
        output_text_sha256: format!("{:x}", text_hash.finalize()),
        inter_token_times_valid: itl_ms.len() + 1 == generated_tokens,
        contention_check_available,
        engine_prefill_ms,
        ttft_ms,
        prefill_tok_per_s,
        decode_tok_per_s,
        e2e_ms,
        itl_p50_ms: percentile_ms(&itl_ms, 50.0),
        itl_p95_ms: percentile_ms(&itl_ms, 95.0),
        itl_p99_ms: percentile_ms(&itl_ms, 99.0),
        itl_ms,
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

fn aggregate(shape: &CoupledShape, warmup: CoupledRep, reps: Vec<CoupledRep>) -> CoupledResult {
    let deterministic_output_match = !reps.is_empty()
        && reps.iter().all(|r| {
            r.output_sha256 == warmup.output_sha256 && r.prompt_sha256 == warmup.prompt_sha256
        });
    let any_contention_detected = reps.iter().any(|r| r.host_contention_detected);
    let accepted = reps
        .iter()
        .filter(|r| {
            !r.host_contention_detected
                && r.contention_check_available
                && r.cached_prompt_tokens == shape.cached_prefix
                && r.inter_token_times_valid
                && r.prompt_tokens == shape.n_prompt
                && r.generated_tokens == shape.n_gen
                && r.engine_prefill_ms.is_some()
                && r.output_sha256 == warmup.output_sha256
                && r.prompt_sha256 == warmup.prompt_sha256
        })
        .collect::<Vec<_>>();
    let accepted_reps = accepted.len();
    let mean = |metric: fn(&CoupledRep) -> f64| {
        accepted.iter().map(|r| metric(r)).sum::<f64>() / accepted_reps.max(1) as f64
    };
    let itls: Vec<_> = accepted
        .iter()
        .flat_map(|r| r.itl_ms.iter().copied())
        .collect();
    CoupledResult {
        shape: shape.clone(),
        skipped_admission: false,
        qualified: deterministic_output_match
            && accepted_reps == reps.len()
            && warmup.cached_prompt_tokens == shape.cached_prefix,
        accepted_reps,
        warmup_output_sha256: Some(warmup.output_sha256),
        skip_reason: None,
        mean_ttft_ms: mean(|r| r.ttft_ms),
        mean_prefill_tok_per_s: mean(|r| r.prefill_tok_per_s),
        mean_decode_tok_per_s: mean(|r| r.decode_tok_per_s),
        mean_itl_p50_ms: mean(|r| r.itl_p50_ms),
        mean_itl_p95_ms: mean(|r| r.itl_p95_ms),
        mean_itl_p99_ms: mean(|r| r.itl_p99_ms),
        pooled_itl_p50_ms: percentile_ms(&itls, 50.0),
        pooled_itl_p95_ms: percentile_ms(&itls, 95.0),
        pooled_itl_p99_ms: percentile_ms(&itls, 99.0),
        mean_graph_replay_pct: mean(|r| r.decode_graph_replay_pct),
        mean_steady_state_graph_replay_pct: mean(|r| r.steady_state_graph_replay_pct),
        context_slowdown_vs_shortest: None,
        deterministic_output_match,
        any_contention_detected,
        reps,
    }
}

/// Runs all coupled shapes (with 1 warmup per admitted shape, then `spec.repetitions` timed reps),
/// computes context-dependent decode slowdown vs the shortest admitted decode shape, and writes
/// the raw JSON receipt when `spec.json` is set.
pub async fn run_coupled(hanzo: &Hanzo, spec: &CoupledSpec) -> Result<CoupledReport> {
    let mut results = Vec::with_capacity(spec.shapes.len());
    ensure!(
        !spec.shapes.is_empty() && spec.repetitions > 0,
        "benchmark requires shapes and repetitions"
    );
    let config = hanzo
        .config(spec.adapter_sku.as_deref())
        .map_err(anyhow::Error::msg)?;
    let limit = spec
        .max_context_admission
        .min(config.context.unwrap_or(usize::MAX));
    let run_id = format!(
        "{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos()
    );

    for (index, shape) in spec.shapes.iter().enumerate() {
        let total = validate_shape(shape)?;
        if total > limit {
            results.push(CoupledResult {
                shape: shape.clone(),
                skipped_admission: true,
                qualified: false,
                accepted_reps: 0,
                warmup_output_sha256: None,
                skip_reason: Some(format!(
                    "total tokens {total} exceeds admission limit {}",
                    limit
                )),
                mean_ttft_ms: 0.0,
                mean_prefill_tok_per_s: 0.0,
                mean_decode_tok_per_s: 0.0,
                mean_itl_p50_ms: 0.0,
                mean_itl_p95_ms: 0.0,
                mean_itl_p99_ms: 0.0,
                pooled_itl_p50_ms: 0.0,
                pooled_itl_p95_ms: 0.0,
                pooled_itl_p99_ms: 0.0,
                mean_graph_replay_pct: 0.0,
                mean_steady_state_graph_replay_pct: 0.0,
                context_slowdown_vs_shortest: None,
                deterministic_output_match: false,
                any_contention_detected: false,
                reps: Vec::new(),
            });
            continue;
        }

        // Warmup once at this shape (distinct cache salt).
        let warmup = run_one_coupled_rep(
            hanzo,
            shape,
            0,
            spec.adapter_sku.as_deref(),
            spec.memory_namespaces.as_deref(),
            format!("coupled-{run_id}-{index}-warmup"),
        )
        .await?;

        let mut reps = Vec::with_capacity(spec.repetitions);
        for rep in 0..spec.repetitions {
            let r = run_one_coupled_rep(
                hanzo,
                shape,
                rep,
                spec.adapter_sku.as_deref(),
                spec.memory_namespaces.as_deref(),
                format!("coupled-{run_id}-{index}-rep-{rep}"),
            )
            .await?;
            reps.push(r);
        }

        results.push(aggregate(shape, warmup, reps));
    }

    if let Some(base) = results
        .iter()
        .filter(|r| r.qualified && r.mean_decode_tok_per_s > 0.0)
        .min_by_key(|r| r.shape.n_prompt)
        .map(|r| r.mean_decode_tok_per_s)
    {
        for r in &mut results {
            if r.qualified && r.mean_decode_tok_per_s > 0.0 {
                r.context_slowdown_vs_shortest = Some(base / r.mean_decode_tok_per_s);
            }
        }
    }

    let report = CoupledReport {
        engine_version: hanzo_engine::VERSION.into(),
        engine_revision: hanzo_engine::GIT_REVISION.into(),
        backend: BACKEND.into(),
        device: format!("{:?}", config.device.location()),
        features: [
            ("cuda", cfg!(feature = "cuda")),
            ("flash-attn", cfg!(feature = "flash-attn")),
            ("cudnn", cfg!(feature = "cudnn")),
            ("cuda-full", cfg!(feature = "cuda-full")),
            ("rocm", cfg!(feature = "rocm")),
            ("metal", cfg!(feature = "metal")),
            ("vulkan", cfg!(feature = "vulkan")),
        ]
        .into_iter()
        .filter(|(_, enabled)| *enabled)
        .map(|(name, _)| name.to_string())
        .collect(),
        sampler: "greedy-top-k-1".into(),
        max_context_admission: limit,
        memory_namespaces: spec.memory_namespaces.clone(),
        seed: None,
        tokenizer_sha256: None,
        checkpoint_sha256: Vec::new(),
        reference_match: None,
        model_id: spec.model_id.clone(),
        adapter_sku: spec.adapter_sku.clone(),
        results,
    };
    if let Some(path) = &spec.json {
        serde_json::to_writer_pretty(std::fs::File::create_new(path)?, &report)?;
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qsa_boundary_preset_covers_2051_and_2052_and_long_geometries() {
        let shapes = qsa_boundary_preset();
        let prompts: Vec<usize> = shapes
            .iter()
            .filter(|s| s.cached_prefix == 0)
            .map(|s| s.n_prompt)
            .collect();
        let offset = shapes.iter().find(|s| s.cached_prefix == 4096).unwrap();
        assert_eq!(offset.n_prompt - offset.cached_prefix, 2048);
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
    fn sampling_time_counts_token_intervals_and_rejects_truncation() {
        let start = Instant::now();
        let samples = [100, 110, 130].map(|ms| Sample {
            token: 7,
            at: start + std::time::Duration::from_millis(ms),
            step_start: Some(start),
        });
        let (ttft, rate, itl) = timing(start, &samples, 3).unwrap();
        assert_eq!(ttft, 100.0);
        assert_eq!(itl, [10., 20.]);
        assert!((rate - 2.0 / 0.03).abs() < 1e-8);
        assert!(timing(start, &samples, 4).is_err());
        assert!(timing(start, &[], 0).is_err());
        assert_eq!(timing(start, &samples[0..1], 1).unwrap().1, 0.);
        assert_ne!(token_hash([1, 2]), token_hash([2, 1]));
    }

    #[test]
    fn reject_malformed_and_overflow_shapes() {
        for (n_prompt, n_gen, cached_prefix) in
            [(0, 1, 0), (1, 0, 0), (3, 1, 3), (usize::MAX, 1, 0)]
        {
            assert!(validate_shape(&CoupledShape {
                label: "bad".into(),
                n_prompt,
                n_gen,
                cached_prefix
            })
            .is_err());
        }
    }

    #[test]
    fn reject_contention_cache_misses_and_drift_but_keep_raw_evidence() {
        let shape = qsa_boundary_preset().pop().unwrap();
        let sample = CoupledRep {
            generated_tokens: shape.n_gen,
            prompt_tokens: shape.n_prompt,
            cached_prompt_tokens: shape.cached_prefix,
            ttft_ms: 15.,
            engine_prefill_ms: Some(14.),
            prompt_sha256: token_hash([1]),
            output_sha256: token_hash([9]),
            contention_check_available: true,
            inter_token_times_valid: true,
            ..Default::default()
        };
        assert!(aggregate(&shape, sample.clone(), vec![sample.clone()]).qualified);
        let mut busy = sample.clone();
        busy.host_contention_detected = true;
        busy.ttft_ms = 999.;
        let mut miss = sample.clone();
        miss.cached_prompt_tokens = 0;
        let mut drift = sample.clone();
        drift.output_sha256 = token_hash([42]);
        let result = aggregate(&shape, sample.clone(), vec![sample, busy, miss, drift]);
        assert_eq!(result.reps.len(), 4);
        assert_eq!(result.accepted_reps, 1);
        assert!(!result.qualified);
        assert!(!result.deterministic_output_match);
        assert!(result.any_contention_detected);
        assert_eq!(result.mean_ttft_ms, 15.);
    }

    #[test]
    fn percentile_ms_computes_exact_p50_p95_p99() {
        let vals: Vec<f64> = (1..=100).map(|x| x as f64).collect();
        assert!((percentile_ms(&vals, 50.0) - 50.5).abs() <= 1.0);
        assert!((percentile_ms(&vals, 95.0) - 95.0).abs() <= 1.0);
        assert!((percentile_ms(&vals, 99.0) - 99.0).abs() <= 1.0);
    }
}
