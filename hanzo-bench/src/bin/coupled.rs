//! coupled — Coupled long-context prefill-and-decode & QSA boundary benchmark driver.
//!
//! Runs coupled `pp -> tg` on the exact same live sequence (measuring TTFT, prefill tok/s,
//! sustained decode tok/s, p50/p95/p99 ITL, CUDA/ROCm decode graph replay %, eager fallback
//! counts by reason, MoE fused kernel dispatch counts, QSA sparse tokens & GPU->CPU syncs,
//! peak RSS, context slowdown, and deterministic greedy output SHA-256).

use std::path::PathBuf;
use std::sync::Arc;

use clap::Parser;
use hanzo_bench::coupled::{
    agent_coupled_preset, qsa_boundary_preset, run_coupled, CoupledShape, CoupledSpec,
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

    /// Write raw JSON receipt to this path.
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
        out.push(CoupledShape {
            label: format!("pp{n_prompt}_tg{n_gen}"),
            n_prompt,
            n_gen,
        });
    }
    Ok(out)
}

async fn build_engine(args: &Args) -> anyhow::Result<(Arc<Hanzo>, String)> {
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
    let device = Device::cuda_if_available(0)?;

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
        .await;
    Ok((hanzo, model_name))
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    initialize_logging();
    let args = Args::parse();
    let shapes = if let Some(ref custom) = args.shapes {
        parse_custom_shapes(custom)?
    } else {
        match args.preset.as_str() {
            "qsa-boundary" => qsa_boundary_preset(),
            "agent" => agent_coupled_preset(),
            other => anyhow::bail!("unknown preset '{other}' (use agent | qsa-boundary)"),
        }
    };

    let (hanzo, model_id) = build_engine(&args).await?;
    let report = run_coupled(
        &hanzo,
        &CoupledSpec {
            model_id,
            shapes,
            repetitions: args.repetitions,
            adapter_sku: args.adapter_sku.clone(),
            memory_namespaces: None,
            max_context_admission: args.max_ctx_admission,
            json: args.json.clone(),
        },
    )
    .await?;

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
            r.mean_itl_p50_ms,
            r.mean_itl_p95_ms,
            r.mean_itl_p99_ms,
            r.mean_steady_state_graph_replay_pct,
            qsa_sp,
            slow,
        );
    }
    Ok(())
}
