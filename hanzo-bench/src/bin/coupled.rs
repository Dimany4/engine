//! coupled — Coupled long-context prefill-and-decode & QSA boundary benchmark driver.
//!
//! Runs coupled `pp -> tg` on the exact same live sequence (measuring TTFT, prefill tok/s,
//! sustained decode tok/s, p50/p95/p99 ITL, CUDA/ROCm decode graph replay %, eager fallback
//! counts by reason, MoE fused kernel dispatch counts, QSA sparse tokens & GPU->CPU syncs,
//! peak RSS, context slowdown, and deterministic greedy output SHA-256).

use anyhow::{ensure, Context};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use clap::Parser;
use hanzo_bench::coupled::{
    agent_coupled_preset, qsa_boundary_preset, run_coupled, CoupledRep, CoupledReport,
    CoupledShape, CoupledSpec,
};
use hanzo_engine::{
    get_auto_device_map_params, get_model_dtype, initialize_logging, paged_attn_supported, Builder,
    DefaultSchedulerMethod, DeviceMapSetting, Hanzo, Loader, LoaderBuilder, MemoryGpuConfig,
    ModelSelected, PagedAttentionConfig, SchedulerConfig, TokenSource,
};
use hanzo_ml::Device;

#[derive(Parser)]
#[command(
    name = "coupled",
    about = "Coupled prefill+decode and QSA boundary benchmark"
)]
struct Args {
    #[command(subcommand)]
    model: ModelSelected,

    /// Preset: `agent` (512->256..131072->1024), `qsa-boundary` (512..131072), or `custom`.
    #[arg(long, default_value = "agent")]
    preset: String,

    /// Custom comma-separated `pp:tg` shapes (e.g. `512:128,2051:64,2052:64,4096:128`).
    #[arg(long)]
    shapes: Option<String>,

    /// Repetitions per shape (in addition to 1 warmup).
    #[arg(long, default_value_t = 3)]
    repetitions: usize,

    /// Total KV cache context length for PagedAttention (tokens).
    #[arg(long, default_value_t = 16_384)]
    paged_ctxt_len: usize,

    /// Maximum `n_prompt + n_gen` admitted (larger shapes are recorded as skipped_admission).
    #[arg(long, default_value_t = 16_384)]
    max_ctx_admission: usize,

    /// Optional adapter or `+`-delimited DeltaStack SKU to route requests through.
    #[arg(long)]
    adapter_sku: Option<String>,

    /// Seed for deterministic execution.
    #[arg(long, default_value_t = 42)]
    seed: u64,

    /// Reverse shape order on alternating runs. Does not change generated IDs.
    #[arg(long)]
    reverse: bool,

    /// An independent coupled receipt using the same local GGUF shards, tokenizer and workloads.
    #[arg(long)]
    reference: Option<PathBuf>,

    /// Require both fused GGUF expert kernels to dispatch in every admitted repetition.
    #[arg(long)]
    require_fused_moe: bool,

    /// Reject sparse attention CPU fallbacks on QSA prefill shapes.
    #[arg(long)]
    require_sparse_gpu: bool,

    /// Require graph replay during decode (only applies to shapes with >1 generated token).
    #[arg(long)]
    require_graph: bool,

    /// Write raw JSON receipt to a new path, including rejected raw samples.
    #[arg(long)]
    json: Option<PathBuf>,
}

fn parse_custom_shapes(spec: &str) -> anyhow::Result<Vec<CoupledShape>> {
    let mut out = Vec::new();
    for item in spec.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let (p, g) = item
            .split_once(':')
            .ok_or_else(|| anyhow::anyhow!("invalid shape '{item}': expected pp:tg"))?;
        let n_prompt: usize = p.parse()?;
        let n_gen: usize = g.parse()?;
        ensure!(
            n_gen > 0 && n_prompt > 0 && n_prompt.checked_add(n_gen).is_some(),
            "invalid shape {item}"
        );
        out.push(CoupledShape {
            label: format!("pp{n_prompt}_tg{n_gen}"),
            cached_prefix: 0,
            n_prompt,
            n_gen,
        });
    }
    ensure!(!out.is_empty(), "expected at least one shape");
    Ok(out)
}

/// The GGUF loader joins filenames in this order, including separately packed PLE shards.
/// Omit fingerprints if the loader resolves files remotely or via a different model format.
fn checkpoint_hashes(model: &ModelSelected) -> anyhow::Result<Vec<String>> {
    let ModelSelected::GGUF {
        quantized_model_id,
        quantized_filename,
        ..
    } = model
    else {
        return Ok(vec![]);
    };
    let root = Path::new(quantized_model_id);
    if !root.is_dir() {
        return Ok(vec![]);
    }
    quantized_filename
        .split(hanzo_engine::GGUF_MULTI_FILE_DELIMITER)
        .map(|filename| {
            let mut shard = std::fs::File::open(root.join(filename))?;
            let mut hasher = Sha256::new();
            ensure!(
                std::io::copy(&mut shard, &mut hasher)? > 0,
                "empty GGUF shard"
            );
            Ok(format!("{:x}", hasher.finalize()))
        })
        .collect()
}

fn matches_reference(report: &CoupledReport, reference: &CoupledReport) -> bool {
    !report.checkpoint_sha256.is_empty()
        && report.checkpoint_sha256 == reference.checkpoint_sha256
        && report.tokenizer_sha256.is_some()
        && report.tokenizer_sha256 == reference.tokenizer_sha256
        && report.seed == reference.seed
        && report.sampler == reference.sampler
        && report.adapter_sku == reference.adapter_sku
        && report.memory_namespaces == reference.memory_namespaces
        && reference.reference_match != Some(false)
        && report.results.iter().any(|r| !r.skipped_admission)
        && report
            .results
            .iter()
            .filter(|r| !r.skipped_admission)
            .all(|r| {
                let Some(other) = reference.results.iter().find(|o| o.shape == r.shape) else {
                    return false;
                };
                let Some(first) = r.reps.first() else {
                    return false;
                };
                r.qualified
                    && other.qualified
                    && !other.skipped_admission
                    && !other.reps.is_empty()
                    && other.reps.iter().all(|rep| {
                        rep.prompt_sha256 == first.prompt_sha256
                            && rep.output_sha256 == first.output_sha256
                            && rep.output_text_sha256 == first.output_text_sha256
                            && rep.generated_tokens == first.generated_tokens
                            && rep.prompt_tokens == first.prompt_tokens
                            && rep.cached_prompt_tokens == first.cached_prompt_tokens
                            && rep.contention_check_available
                            && !rep.host_contention_detected
                    })
            })
}

fn dispatch_ok(rep: &CoupledRep, qsa: bool, sparse_gpu: bool, fused: bool, graph: bool) -> bool {
    let t = &rep.telemetry;
    let sparse = rep.prompt_tokens > 2051;
    ((!qsa && !sparse_gpu) || sparse == (t.qsa_sparse_prefill_tokens > 0))
        && (!sparse_gpu
            || !sparse
            || (t.total_qsa_sparse_prefill_gpu_calls() > 0
                && t.qsa_sparse_prefill_cpu_fallback_calls == 0))
        && (!fused
            || (t.moe_gguf_gate_up_silu_fused > 0 && t.moe_gguf_down_weighted_combine_fused > 0))
        && (!graph || rep.generated_tokens <= 1 || t.decode_graph_replays > 0)
}

async fn build_engine(args: &Args) -> anyhow::Result<(Arc<Hanzo>, String, String)> {
    let dtype = get_model_dtype(&args.model)?;
    let auto_device_map_params = get_auto_device_map_params(&args.model)?;
    let loader: Box<dyn Loader> = LoaderBuilder::new(args.model.clone()).build()?;
    let model_name = loader.get_id().to_string();

    #[cfg(feature = "vulkan")]
    let device = Device::new_vulkan(0)?;
    #[cfg(all(feature = "rocm", not(feature = "vulkan")))]
    let device = Device::new_rocm(0)?;
    #[cfg(all(feature = "metal", not(feature = "rocm"), not(feature = "vulkan")))]
    let device = Device::new_metal(0)?;
    #[cfg(all(not(feature = "metal"), not(feature = "rocm"), not(feature = "vulkan")))]
    let device = if cfg!(feature = "cuda") {
        Device::new_cuda(0)?
    } else {
        Device::Cpu
    };

    device.set_seed(args.seed)?;

    let cache_config = if paged_attn_supported() {
        Some(PagedAttentionConfig::new(
            None,
            MemoryGpuConfig::ContextSize(args.paged_ctxt_len),
            Default::default(),
        )?)
    } else {
        None
    };

    let pipeline = loader.load_model_from_hf(
        None,
        TokenSource::CacheToken,
        &dtype,
        &device,
        false,
        DeviceMapSetting::Auto(auto_device_map_params),
        None,
        cache_config,
    )?;

    let tokenizer = pipeline
        .lock()
        .await
        .tokenizer()
        .context("missing tokenizer")?;
    let mut tokenizer_json = serde_json::to_value(tokenizer.as_ref())?;
    tokenizer_json.sort_all_objects();
    let tokenizer_sha256 = format!("{:x}", Sha256::digest(serde_json::to_vec(&tokenizer_json)?));

    let scheduler_config = if let Some(ref cfg) = pipeline.lock().await.get_metadata().cache_config
    {
        SchedulerConfig::PagedAttentionMeta {
            max_num_seqs: 4,
            config: cfg.clone(),
        }
    } else {
        SchedulerConfig::DefaultScheduler {
            method: DefaultSchedulerMethod::Fixed(4.try_into().unwrap()),
        }
    };

    let hanzo = Builder::new(pipeline, scheduler_config, false, None)
        .with_disable_eos_stop(true)
        .with_no_prefix_cache(false)
        .build()
        .await?;
    Ok((hanzo, model_name, tokenizer_sha256))
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    initialize_logging();
    let args = Args::parse();
    ensure!(
        args.repetitions > 0 && args.max_ctx_admission > 0 && args.paged_ctxt_len > 0,
        "invalid zero repetitions or context"
    );
    if let Some(path) = &args.json {
        ensure!(!path.exists(), "receipt already exists");
    }
    let reference: Option<CoupledReport> = args
        .reference
        .as_ref()
        .map(|path| -> anyhow::Result<_> {
            Ok(serde_json::from_reader(std::fs::File::open(path)?)?)
        })
        .transpose()?;
    let qsa = args.shapes.is_none() && args.preset == "qsa-boundary";
    let mut shapes = if let Some(ref custom) = args.shapes {
        parse_custom_shapes(custom)?
    } else {
        match args.preset.as_str() {
            "qsa-boundary" => qsa_boundary_preset(),
            "agent" => agent_coupled_preset(),
            other => anyhow::bail!("unknown preset '{other}' (use agent | qsa-boundary)"),
        }
    };

    if args.reverse {
        shapes.reverse();
    }
    let checkpoint_sha256 = checkpoint_hashes(&args.model)?;
    if reference.is_some() {
        ensure!(
            !checkpoint_sha256.is_empty(),
            "reference comparison requires local GGUF files"
        );
    }
    let (hanzo, model_id, tokenizer_sha256) = build_engine(&args).await?;
    let mut report = run_coupled(
        &hanzo,
        &CoupledSpec {
            model_id,
            shapes,
            repetitions: args.repetitions,
            adapter_sku: args.adapter_sku.clone(),
            memory_namespaces: None,
            max_context_admission: args.max_ctx_admission,
            json: None,
        },
    )
    .await?;
    report.seed = Some(args.seed);
    report.tokenizer_sha256 = Some(tokenizer_sha256);
    report.checkpoint_sha256 = checkpoint_sha256;
    for result in &mut report.results {
        if !result.reps.iter().all(|r| {
            dispatch_ok(
                r,
                qsa,
                args.require_sparse_gpu,
                args.require_fused_moe,
                args.require_graph,
            )
        }) {
            result.qualified = false;
            result.skip_reason = Some("missing expected kernel dispatch".to_owned());
        }
    }
    report.reference_match = reference
        .as_ref()
        .map(|baseline| matches_reference(&report, baseline));
    if let Some(path) = &args.json {
        serde_json::to_writer_pretty(std::fs::File::create_new(path)?, &report)?;
    }

    println!(
        "{:<26} {:>7} {:>5} {:>9} {:>10} {:>10} {:>8} {:>8} {:>8} {:>8} {:>8} {:>9}",
        "shape",
        "pp",
        "tg",
        "ttft_ms",
        "pp_t/s",
        "tg_t/s",
        "p50_ms",
        "p95_ms",
        "p99_ms",
        "graph%",
        "qsa_sp",
        "slowdown"
    );
    for r in &report.results {
        if r.skipped_admission {
            println!(
                "{:<26} {:>7} {:>5}  SKIPPED ({})",
                r.shape.label,
                r.shape.n_prompt,
                r.shape.n_gen,
                r.skip_reason.as_deref().unwrap_or("admission")
            );
            continue;
        }
        if !r.qualified {
            eprintln!(
                "{} REJECTED, {}/{} clean samples, {}",
                r.shape.label,
                r.accepted_reps,
                r.reps.len(),
                r.skip_reason
                    .as_deref()
                    .unwrap_or("check token hashes, cached prefix and host load in raw samples")
            );
            continue;
        }
        let qsa_sp = r
            .reps
            .first()
            .map_or(0, |rep| rep.telemetry.qsa_sparse_prefill_tokens);
        let slow = r
            .context_slowdown_vs_shortest
            .map(|s| format!("{s:.2}x"))
            .unwrap_or_else(|| "-".into());
        println!(
            "{:<26} {:>7} {:>5} {:>9.1} {:>10.1} {:>10.2} {:>8.2} {:>8.2} {:>8.2} {:>7.1}% {:>8} {:>9}",
            r.shape.label,
            r.shape.n_prompt,
            r.shape.n_gen,
            r.mean_ttft_ms,
            r.mean_prefill_tok_per_s,
            r.mean_decode_tok_per_s,
            r.pooled_itl_p50_ms,
            r.pooled_itl_p95_ms,
            r.pooled_itl_p99_ms,
            r.mean_steady_state_graph_replay_pct,
            qsa_sp,
            slow,
        );
    }
    ensure!(
        report.reference_match != Some(false),
        "reference metadata, inputs, or generated tokens differ"
    );
    let admitted: Vec<_> = report
        .results
        .iter()
        .filter(|r| !r.skipped_admission)
        .collect();
    ensure!(
        !admitted.is_empty() && admitted.iter().all(|r| r.qualified),
        "no valid run or one or more shapes rejected"
    );
    if args.require_sparse_gpu {
        ensure!(
            admitted.iter().any(|r| r.shape.n_prompt > 2051),
            "no sparse shapes admitted"
        );
    }
    if args.require_graph {
        ensure!(
            admitted.iter().any(|r| r.shape.n_gen > 1),
            "no decode shapes admitted"
        );
    }
    if qsa {
        ensure!(
            admitted.iter().any(|r| r.shape.cached_prefix > 0),
            "incremental sparse prefill not admitted"
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dispatch_proof_rejects_missing_sparse_kernel_and_eager_graph() {
        let mut rep = CoupledRep {
            prompt_tokens: 2051,
            generated_tokens: 2,
            ..Default::default()
        };
        assert!(dispatch_ok(&rep, true, true, false, false));
        rep.prompt_tokens = 2052;
        assert!(!dispatch_ok(&rep, true, true, false, false));
        rep.telemetry.qsa_sparse_prefill_tokens = 1;
        rep.telemetry.qsa_sparse_prefill_cuda_calls = 1;
        assert!(dispatch_ok(&rep, true, true, false, false));
        assert!(!dispatch_ok(&rep, true, true, false, true));
        rep.telemetry.decode_graph_replays = 1;
        assert!(dispatch_ok(&rep, true, true, false, true));
        assert!(!dispatch_ok(&rep, true, true, true, true));
        rep.telemetry.qsa_sparse_prefill_cpu_fallback_calls = 1;
        assert!(!dispatch_ok(&rep, true, true, false, true));
    }

    #[test]
    fn custom_shapes_need_valid_sized_positive_inputs() {
        assert!(parse_custom_shapes("").is_err());
        assert!(parse_custom_shapes("4:0").is_err());
        assert!(parse_custom_shapes(&format!("{}:2", usize::MAX)).is_err());
        let shapes = parse_custom_shapes("512:1, 2052:128").unwrap();
        assert_eq!((shapes[1].n_prompt, shapes[1].n_gen), (2052, 128));
    }
}
