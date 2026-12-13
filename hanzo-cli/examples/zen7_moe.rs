//! Native Zen 7 35B-A3B inference benchmark for Hanzo Engine.
//!
//! Works with both MLX AFQ safetensors checkpoints (e.g. `a 3-bit MLX checkpoint`,
//! `4bit-text`, `oQ4e-mtp`) and GGUF checkpoints.
//!
//! Usage:
//! ```bash
//! METAL_COMPUTE_PER_BUFFER=1000 cargo run --release -p hanzo-cli --features metal \
//!   --example zen7_moe -- ~/.hanzo/models/Zen7-35B-A3B-3bit-text
//! ```

use std::path::PathBuf;
use std::time::Instant;

use anyhow::{bail, Result};
use either::Either;
use hanzo_engine::{
    ModelDType, ModelSelected, NormalRequest, Request, RequestMessage, Response, SamplingParams,
    TokenSource,
};
use hanzo_server_core::server::ServerBuilder;
use indexmap::IndexMap;
use serde::Serialize;
use tokio::sync::mpsc::channel;

#[derive(Debug, Serialize)]
struct PromptBenchResult {
    label: String,
    prompt_tokens: usize,
    completion_tokens: usize,
    prompt_tok_per_sec: f32,
    decode_tok_per_sec: f32,
    wall_ms: f64,
    preview: String,
}

#[derive(Debug, Serialize)]
struct BenchReport {
    model: String,
    load_sec: f64,
    results: Vec<PromptBenchResult>,
}

fn build_model_selected(model: &str) -> ModelSelected {
    let path = PathBuf::from(model);
    if model.ends_with(".gguf") {
        let dir = path
            .parent()
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_else(|| ".".to_string());
        let file = path
            .file_name()
            .map(|f| f.to_string_lossy().into_owned())
            .unwrap_or_else(|| model.to_string());
        ModelSelected::GGUF {
            tok_model_id: None,
            quantized_model_id: dir,
            quantized_filename: file,
            dtype: ModelDType::Auto,
            topology: None,
            rope_yarn_factor: None,
            max_seq_len: 8192,
            max_batch_size: 1,
        }
    } else {
        ModelSelected::Run {
            model_id: model.to_string(),
            tokenizer_json: None,
            dtype: ModelDType::Auto,
            topology: None,
            organization: Default::default(),
            write_uqff: None,
            from_uqff: None,
            imatrix: None,
            calibration_file: None,
            max_edge: None,
            max_seq_len: 8192,
            max_batch_size: 1,
            max_num_images: None,
            max_image_length: None,
            hf_cache_path: None,
            matformer_config_path: None,
            matformer_slice_name: None,
        }
    }
}

async fn run_prompt(
    engine: &hanzo_engine::Hanzo,
    label: &str,
    prompt: &str,
    max_tokens: usize,
) -> Result<PromptBenchResult> {
    let mut msg = IndexMap::new();
    msg.insert("role".to_string(), Either::Left("user".to_string()));
    msg.insert("content".to_string(), Either::Left(prompt.to_string()));

    let mut sp = SamplingParams::deterministic();
    sp.max_len = Some(max_tokens);

    let (tx, mut rx) = channel(1);
    let req = NormalRequest::new_simple(
        RequestMessage::Chat {
            messages: vec![msg],
            enable_thinking: None,
            reasoning_effort: None,
            preserve_thinking: None,
        },
        sp,
        tx,
        engine.next_request_id(),
        None,
        None,
    );

    let t0 = Instant::now();
    engine
        .get_sender(None)?
        .send(Request::Normal(Box::new(req)))
        .await?;
    let resp = rx
        .recv()
        .await
        .ok_or_else(|| anyhow::anyhow!("engine channel closed"))?;
    let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;

    match resp {
        Response::Done(done) => {
            let content = done
                .choices
                .first()
                .and_then(|c| {
                    c.message
                        .content
                        .as_deref()
                        .filter(|s| !s.trim().is_empty())
                        .or(c.message.reasoning_content.as_deref())
                        .map(str::to_string)
                })
                .unwrap_or_default();
            let preview = content
                .chars()
                .take(180)
                .collect::<String>()
                .replace('\n', " ");
            Ok(PromptBenchResult {
                label: label.to_string(),
                prompt_tokens: done.usage.prompt_tokens,
                completion_tokens: done.usage.completion_tokens,
                prompt_tok_per_sec: done.usage.avg_prompt_tok_per_sec,
                decode_tok_per_sec: done.usage.avg_compl_tok_per_sec,
                wall_ms,
                preview,
            })
        }
        Response::InternalError(e) => bail!("internal error: {e}"),
        Response::ValidationError(e) => bail!("validation error: {e}"),
        Response::ModelError(msg, _) => bail!("model error: {msg}"),
        _ => bail!("unexpected response variant"),
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    let model = std::env::args()
        .nth(1)
        .or_else(|| std::env::var("ZEN7_BENCH_MODEL").ok())
        .unwrap_or_else(|| {
            let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_string());
            format!("{home}/.hanzo/models/Zen7-35B-A3B-3bit-text")
        });
    let max_tokens: usize = std::env::var("ZEN7_MAX_TOKENS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(128);

    eprintln!("[zen7_moe] loading {model} ...");
    let t_load = Instant::now();
    let state = ServerBuilder::new()
        .with_model(build_model_selected(&model))
        .with_token_source(TokenSource::CacheToken)
        .with_interactive_mode(false)
        .build()
        .await?;
    let load_sec = t_load.elapsed().as_secs_f64();
    eprintln!("[zen7_moe] loaded in {load_sec:.2}s");

    let long_ctx = format!(
        "{}Summarize in one sentence what architectural features are listed above.",
        "The Zen 7 hybrid MoE architecture combines 3:1 Gated DeltaNet linear attention with Qwen Sparse Attention, Hyper-Connections, and Per-Layer N-gram Embeddings. "
            .repeat(25)
    );
    let cases = [
        (
            "short_technical",
            "Explain in 3 concise bullets how Mixture-of-Experts with Gated DeltaNet scales to 1M context.",
        ),
        (
            "math_verify",
            "Compute (13^2 - 19) / 15 and show one line of verification.",
        ),
        ("long_prefill_750tok", long_ctx.as_str()),
    ];

    let mut results = Vec::with_capacity(cases.len());
    for (label, prompt) in cases {
        let r = run_prompt(&state, label, prompt, max_tokens).await?;
        eprintln!(
            "[zen7_moe] {:20} prompt={:4} tok @ {:6.1} t/s | decode={:3} tok @ {:5.1} t/s | wall={:.2}s",
            r.label,
            r.prompt_tokens,
            r.prompt_tok_per_sec,
            r.completion_tokens,
            r.decode_tok_per_sec,
            r.wall_ms / 1000.0
        );
        results.push(r);
    }

    let report = BenchReport {
        model,
        load_sec,
        results,
    };
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
