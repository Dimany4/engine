use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::str::FromStr;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use clap::{Args, ValueEnum};
use comfy_table::{presets::UTF8_FULL, Cell, Color, ContentArrangement, Table};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::sync::oneshot;

use hanzo_engine::{
    auto_tune, collect_system_info, AutoTuneRequest, FitStatus, ModelSelected, QualityTier,
    SystemInfo,
};

use crate::args::{GlobalOptions, MatformerSelection, ModelType, TuneProfileArg};

use super::serve::{
    convert_to_model_selected, extract_device_settings, extract_isq_setting, extract_quant_flag,
};

// ============================================================================
// Static quantization / VRAM auto-tune recommender (backwards-compatible path)
// ============================================================================

pub async fn run_tune(
    model_type: ModelType,
    global: GlobalOptions,
    profile: TuneProfileArg,
    json: bool,
    emit_config: Option<PathBuf>,
) -> Result<()> {
    let model_selected = convert_to_model_selected(&model_type, &MatformerSelection::default())?;
    let (cpu, _device_layers) = extract_device_settings(&model_type);
    let requested = match extract_quant_flag(&model_type) {
        Some(v) if v.trim().eq_ignore_ascii_case("auto") => {
            anyhow::bail!("`--quant auto` is meaningless for `tune`; tune is the recommender")
        }
        Some(v) => Some(v),
        None => extract_isq_setting(&model_type),
    };
    let requested_isq = requested
        .as_deref()
        .map(|s| {
            hanzo_engine::parse_isq_value(s, None)
                .map_err(|err| anyhow::anyhow!("Invalid quantization value: {err}"))
        })
        .transpose()?;

    let request = AutoTuneRequest {
        model: model_selected.clone(),
        token_source: global.token_source,
        hf_revision: None,
        force_cpu: cpu,
        profile: profile.into(),
        requested_isq,
    };

    let result = auto_tune(request)?;

    if let Some(ref path) = emit_config {
        let toml = emit_toml_config(&model_type, &model_selected, &result)?;
        std::fs::write(path, toml)?;
        println!("Wrote config to {}", path.display());
    }

    if json {
        let out = serde_json::to_string_pretty(&result)?;
        println!("{out}");
        return Ok(());
    }

    println!();
    println!("Tuning Analysis");
    println!("===============");
    println!();
    println!("Model: {}", result.model_id);
    println!("Profile: {:?}", result.profile);
    println!("Backend: {}", result.backend);
    if result.total_vram_bytes > 0 {
        println!("Total VRAM: {:.1} GB", result.total_vram_bytes as f64 / 1e9);
    }
    println!();

    if !result.notes.is_empty() {
        for note in &result.notes {
            println!("[INFO] {note}");
        }
        println!();
    }

    println!("Quantization Options");
    println!("--------------------");

    let mut table = Table::new();
    table
        .load_preset(UTF8_FULL)
        .set_content_arrangement(ContentArrangement::Dynamic)
        .set_header(vec![
            Cell::new("Quant"),
            Cell::new("Est. Size"),
            Cell::new("VRAM %"),
            Cell::new("Context Room"),
            Cell::new("Quality"),
            Cell::new("Status"),
        ]);

    for candidate in &result.candidates {
        let size_str = format!("{:.2} GB", candidate.estimated_size_bytes as f64 / 1e9);
        let vram_pct = format!("{:.0}%", candidate.vram_usage_percent * 100.0);
        let context_str = {
            let base = if candidate.max_context_tokens >= 1000 {
                format!("{}k", candidate.max_context_tokens / 1000)
            } else {
                format!("{}", candidate.max_context_tokens)
            };
            if candidate.context_is_model_max {
                format!("{base} (max)")
            } else {
                base
            }
        };

        let quality_str = match candidate.quality {
            QualityTier::Baseline => "Baseline",
            QualityTier::NearLossless => "Near-lossless",
            QualityTier::Good => "Good",
            QualityTier::Acceptable => "Acceptable",
            QualityTier::Degraded => "Degraded",
        };

        let (status_str, status_color) = match candidate.fit_status {
            FitStatus::Fits if candidate.recommended => ("🚀 Recommended", Color::Green),
            FitStatus::Fits => ("✅ Fits", Color::Green),
            FitStatus::Hybrid if candidate.recommended => {
                ("🚀 Recommended (Hybrid)", Color::Yellow)
            }
            FitStatus::Hybrid => ("⚠️ Hybrid", Color::Yellow),
            FitStatus::TooLarge => ("❌ Too Large", Color::Red),
        };

        table.add_row(vec![
            Cell::new(&candidate.isq_name),
            Cell::new(&size_str),
            Cell::new(&vram_pct),
            Cell::new(&context_str),
            Cell::new(quality_str),
            Cell::new(status_str).fg(status_color),
        ]);
    }

    println!("{table}");
    println!();

    if !result.warnings.is_empty() {
        println!();
        for warning in &result.warnings {
            println!("[WARN] {warning}");
        }
    }

    println!();
    println!("Recommended Command");
    println!("-------------------");
    if let Some(ref path) = emit_config {
        println!("  hanzo from-config --file {}", path.display());
        println!();
        println!("Or equivalently:");
    }
    println!("  {}", result.recommended_command);
    println!();

    if let Some(mode) = &result.paged_attn_mode {
        if mode != "off" {
            println!("[INFO] PagedAttention is available (mode: {mode})");
        }
    }

    Ok(())
}

fn emit_toml_config(
    model_type: &ModelType,
    model_selected: &ModelSelected,
    result: &hanzo_engine::AutoTuneResult,
) -> Result<String> {
    let mut out = String::new();
    out.push_str("command = \"serve\"\n\n");
    out.push_str("[server]\n");
    out.push_str("host = \"0.0.0.0\"\n");
    out.push_str("port = 1234\n\n");
    out.push_str("[runtime]\n");
    out.push_str("max_seqs = 32\n\n");

    out.push_str("[[models]]\n");
    out.push_str(&format!("kind = \"{}\"\n", model_kind(model_type)));
    out.push_str(&format!("model_id = \"{}\"\n", result.model_id));
    if let Some(dtype) = model_dtype(model_selected) {
        out.push_str(&format!("dtype = \"{}\"\n", dtype));
    }

    if let Some(isq) = result.recommended_isq {
        out.push_str("\n[models.quantization]\n");
        out.push_str(&format!("in_situ_quant = \"{:?}\"\n", isq));
    }

    if let Some(spec) = &result.device_layers_cli {
        let items = spec
            .split(';')
            .filter(|s| !s.trim().is_empty())
            .map(|s| format!("\"{}\"", s))
            .collect::<Vec<_>>()
            .join(", ");
        out.push_str("\n[models.device]\n");
        out.push_str(&format!("device_layers = [{items}]\n"));
    }

    Ok(out)
}

fn model_kind(model_type: &ModelType) -> &'static str {
    match model_type {
        ModelType::Auto { .. } => "auto",
        ModelType::Text { .. } => "text",
        ModelType::Multimodal { .. } => "multimodal",
        ModelType::Diffusion { .. } => "diffusion",
        ModelType::Speech { .. } => "speech",
        ModelType::Animation { .. } => "animation",
        ModelType::Embedding { .. } => "embedding",
    }
}

fn model_dtype(model_selected: &ModelSelected) -> Option<&'static str> {
    use hanzo_engine::ModelDType;
    match model_selected {
        ModelSelected::Plain { dtype, .. }
        | ModelSelected::Lora { dtype, .. }
        | ModelSelected::XLora { dtype, .. }
        | ModelSelected::GGUF { dtype, .. }
        | ModelSelected::GGML { dtype, .. }
        | ModelSelected::LoraGGUF { dtype, .. }
        | ModelSelected::XLoraGGUF { dtype, .. }
        | ModelSelected::LoraGGML { dtype, .. }
        | ModelSelected::XLoraGGML { dtype, .. }
        | ModelSelected::MultimodalPlain { dtype, .. }
        | ModelSelected::DiffusionPlain { dtype, .. }
        | ModelSelected::Run { dtype, .. }
        | ModelSelected::Speech { dtype, .. }
        | ModelSelected::Animation { dtype, .. }
        | ModelSelected::Embedding { dtype, .. } => Some(match dtype {
            ModelDType::Auto => "auto",
            ModelDType::F16 => "f16",
            ModelDType::BF16 => "bf16",
            ModelDType::F32 => "f32",
        }),
        ModelSelected::Toml { .. } | ModelSelected::MultiModel { .. } => None,
    }
}

// ============================================================================
// Declarative native live tuning sweep (`hanzo-engine tune --preset / --spec`)
// ============================================================================

/// Declarative tuning sweep preset.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum TunePreset {
    /// Fast single-point sanity sweep across core workloads.
    Quick,
    /// Interactive coding-agent sweep (chunked prefill, decode share, DFlash, prefix cache, stall ITL).
    CodingAgent,
    /// High-concurrency batched throughput sweep (FP8 vs BF16 KV, chunk sizes, B=1..24).
    Throughput,
    /// Full Cartesian matrix across loops, KV cache, chunks, decode shares, DFlash, and all batches.
    Full,
}

/// DFlash speculative decoding mode for a matrix point.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum DflashMode {
    Off,
    On,
}

impl FromStr for DflashMode {
    type Err = String;
    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "off" | "false" | "0" | "no" => Ok(Self::Off),
            "on" | "true" | "1" | "yes" | "auto" => Ok(Self::On),
            other => Err(format!(
                "invalid dflash mode `{other}` (expected `off` or `on`)"
            )),
        }
    }
}

/// Scoring objective controlling how matrix points are ranked.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ScoringObjective {
    Balanced,
    CodingAgent,
    Latency,
    Throughput,
}

/// CLI options for live declarative serving sweeps on `hanzo-engine tune`.
#[derive(Args, Clone, Debug, Default)]
pub struct TuneSweepArgs {
    /// Explicitly run live serving sweep mode (auto-enabled by any sweep flag below).
    #[arg(long)]
    pub sweep: bool,

    /// Declarative tuning preset (`quick`, `coding-agent`, `throughput`, `full`).
    #[arg(long, value_enum)]
    pub preset: Option<TunePreset>,

    /// Path to a declarative `tune.toml` specification file.
    #[arg(long)]
    pub spec: Option<PathBuf>,

    /// Effort loop counts to sweep (`--num-loops`), comma-separated (e.g. `1,3`).
    #[arg(long, value_delimiter = ',')]
    pub loops: Option<Vec<usize>>,

    /// PagedAttention KV cache types to sweep (`--pa-cache-type`), comma-separated (e.g. `f8e4m3,auto`).
    #[arg(long = "kv-cache", value_delimiter = ',')]
    pub kv_cache: Option<Vec<String>>,

    /// Prefill chunk sizes to sweep (`--prefill-chunk-size`), comma-separated (e.g. `2048,4096,8192`).
    #[arg(long = "prefill-chunks", value_delimiter = ',')]
    pub prefill_chunks: Option<Vec<usize>>,

    /// Decode-share scheduler ratios (`HANZO_DECODE_SHARE`), comma-separated (e.g. `0.5,0.7`).
    #[arg(long = "decode-shares", value_delimiter = ',')]
    pub decode_shares: Option<Vec<f64>>,

    /// DFlash speculative decoding states to sweep (`off,on`), comma-separated.
    #[arg(long, value_delimiter = ',')]
    pub dflash: Option<Vec<DflashMode>>,

    /// Optional explicit DFlash 2 drafter checkpoint directory when `dflash=on`.
    #[arg(long = "dflash-model")]
    pub dflash_model: Option<String>,

    /// Concurrency batch sizes to benchmark, comma-separated (e.g. `1,4,8,16,24`).
    #[arg(long, value_delimiter = ',')]
    pub batches: Option<Vec<usize>>,

    /// Target token length for repeated long-prefix cache-hit TTFT test (`0` skips).
    #[arg(long = "prefix-tokens")]
    pub prefix_tokens: Option<usize>,

    /// Target token length for uncached long-prefill + concurrent decode stall test (`0` skips).
    #[arg(long = "long-prompt-tokens")]
    pub long_prompt_tokens: Option<usize>,

    /// Max completion tokens per benchmark request.
    #[arg(long = "max-tokens")]
    pub max_tokens: Option<usize>,

    /// Number of timed B=1 requests per matrix point.
    #[arg(long = "b1-iters")]
    pub b1_iters: Option<usize>,

    /// GPU selector: `primary`, `all`, or comma-separated GPU indices/UUIDs/PCI bus IDs (e.g. `0,1`).
    #[arg(long)]
    pub gpus: Option<String>,

    /// Run an asymmetric multi-GPU parallel throughput test (one server per GPU, no TP).
    #[arg(long = "parallel-gpus")]
    pub parallel_gpus: bool,

    /// Print resolved hardware, matrix, and exact spawn commands without launching servers.
    #[arg(long = "dry-run")]
    pub dry_run: bool,

    /// Write full structured JSON sweep report to this file path.
    #[arg(long = "out-json")]
    pub out_json: Option<PathBuf>,

    /// Maximum seconds to wait for each spawned server to pass `/health` (default: 300).
    #[arg(long = "startup-timeout")]
    pub startup_timeout: Option<u64>,

    /// Override `hanzo-engine` binary path (defaults to `std::env::current_exe()`).
    #[arg(long)]
    pub binary: Option<PathBuf>,

    /// Extra CLI arguments forwarded verbatim to every spawned `hanzo-engine serve` process.
    #[arg(long = "extra-serve-arg")]
    pub extra_serve_args: Vec<String>,
}

impl TuneSweepArgs {
    /// Returns `true` when any live sweep option is present on the CLI.
    pub fn is_sweep_mode(&self) -> bool {
        self.sweep
            || self.preset.is_some()
            || self.spec.is_some()
            || self.loops.is_some()
            || self.kv_cache.is_some()
            || self.prefill_chunks.is_some()
            || self.decode_shares.is_some()
            || self.dflash.is_some()
            || self.dflash_model.is_some()
            || self.batches.is_some()
            || self.prefix_tokens.is_some()
            || self.long_prompt_tokens.is_some()
            || self.max_tokens.is_some()
            || self.b1_iters.is_some()
            || self.gpus.is_some()
            || self.parallel_gpus
            || self.dry_run
            || self.out_json.is_some()
            || self.startup_timeout.is_some()
            || self.binary.is_some()
            || !self.extra_serve_args.is_empty()
    }
}

// ----------------------------------------------------------------------------
// Declarative TOML DSL (`--spec tune.toml`)
// ----------------------------------------------------------------------------

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct TuneSpecFile {
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub preset: Option<TunePreset>,
    #[serde(default)]
    pub gpus: Option<String>,
    #[serde(default)]
    pub dflash_model: Option<String>,
    #[serde(default)]
    pub parallel_gpus: Option<bool>,
    #[serde(default)]
    pub startup_timeout_secs: Option<u64>,
    #[serde(default)]
    pub extra_serve_args: Vec<String>,
    #[serde(default)]
    pub matrix: MatrixSpec,
    #[serde(default)]
    pub workload: WorkloadSpec,
    #[serde(default)]
    pub scoring: ScoringSpec,
    #[serde(default)]
    pub configs: Vec<ExplicitConfigSpec>,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct MatrixSpec {
    #[serde(default)]
    pub loops: Option<Vec<usize>>,
    #[serde(default)]
    pub kv_cache: Option<Vec<String>>,
    #[serde(default)]
    pub prefill_chunks: Option<Vec<usize>>,
    #[serde(default)]
    pub decode_shares: Option<Vec<f64>>,
    #[serde(default)]
    pub dflash: Option<Vec<DflashMode>>,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct WorkloadSpec {
    #[serde(default)]
    pub batches: Option<Vec<usize>>,
    #[serde(default)]
    pub prefix_tokens: Option<usize>,
    #[serde(default)]
    pub long_prompt_tokens: Option<usize>,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub b1_iters: Option<usize>,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct ScoringSpec {
    #[serde(default)]
    pub objective: Option<ScoringObjective>,
    #[serde(default)]
    pub b1_decode_weight: Option<f64>,
    #[serde(default)]
    pub batch_agg_weight: Option<f64>,
    #[serde(default)]
    pub ttft_weight: Option<f64>,
    #[serde(default)]
    pub prefix_cache_weight: Option<f64>,
    #[serde(default)]
    pub stall_weight: Option<f64>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ExplicitConfigSpec {
    pub name: String,
    #[serde(default)]
    pub gpu: Option<String>,
    #[serde(default = "default_one")]
    pub loops: usize,
    #[serde(default = "default_kv_auto")]
    pub kv_cache: String,
    #[serde(default = "default_chunk_4096")]
    pub prefill_chunk: usize,
    #[serde(default = "default_share_half")]
    pub decode_share: f64,
    #[serde(default = "default_dflash_off")]
    pub dflash: DflashMode,
}

fn default_one() -> usize {
    1
}
fn default_kv_auto() -> String {
    "auto".to_string()
}
fn default_chunk_4096() -> usize {
    4096
}
fn default_share_half() -> f64 {
    0.5
}
fn default_dflash_off() -> DflashMode {
    DflashMode::Off
}

// ----------------------------------------------------------------------------
// Hardware discovery (CUDA, Metal, ROCm, Vulkan, CPU)
// ----------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct GpuTarget {
    pub backend: String,
    pub index: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub uuid: Option<String>,
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub compute_cap: Option<(u32, u32)>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sm_arch: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vram_total_mib: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vram_free_mib: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pci_bus_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub driver_version: Option<String>,
    pub unified_memory: bool,
    /// Value bound to `CUDA_VISIBLE_DEVICES` / `HIP_VISIBLE_DEVICES` when running on this target.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub visible_selector: Option<String>,
}

impl GpuTarget {
    pub fn short_label(&self) -> String {
        match (&self.backend[..], &self.sm_arch) {
            ("cuda", Some(sm)) => format!("gpu{}:{sm}", self.index),
            ("cuda", None) => format!("gpu{}", self.index),
            ("rocm", Some(gfx)) => format!("rocm{}:{gfx}", self.index),
            (b, _) => format!("{b}{}", self.index),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HardwareInventory {
    pub os: String,
    pub arch: String,
    pub cpu_brand: String,
    pub logical_cores: usize,
    pub ram_total_bytes: u64,
    pub compiled_features: Vec<String>,
    pub gpus: Vec<GpuTarget>,
    pub heterogeneous_gpus: bool,
}

fn current_compiled_features() -> Vec<String> {
    let pairs = [
        ("cuda", cfg!(feature = "cuda")),
        ("metal", cfg!(feature = "metal")),
        ("accelerate", cfg!(feature = "accelerate")),
        ("flash-attn", cfg!(feature = "flash-attn")),
        ("flash-attn-v3", cfg!(feature = "flash-attn-v3")),
        ("cudnn", cfg!(feature = "cudnn")),
        ("nccl", cfg!(feature = "nccl")),
        ("rocm", cfg!(feature = "rocm")),
        ("vulkan", cfg!(feature = "vulkan")),
        ("mkl", cfg!(feature = "mkl")),
    ];
    pairs
        .into_iter()
        .filter_map(|(name, enabled)| enabled.then(|| name.to_string()))
        .collect()
}

fn cmd_stdout(program: &str, args: &[&str]) -> Option<String> {
    let output = std::process::Command::new(program)
        .args(args)
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&output.stdout).trim().to_string();
    (!text.is_empty()).then_some(text)
}

fn parse_compute_cap(s: &str) -> Option<(u32, u32)> {
    let mut parts = s.trim().split('.');
    let major = parts.next()?.parse().ok()?;
    let minor = parts.next()?.parse().ok()?;
    Some((major, minor))
}

fn parse_optional_u64(s: &str) -> Option<u64> {
    let trimmed = s.trim();
    if trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("[n/a]")
        || trimmed.eq_ignore_ascii_case("n/a")
    {
        return None;
    }
    trimmed.parse::<u64>().ok().or_else(|| {
        trimmed
            .parse::<f64>()
            .ok()
            .filter(|v| v.is_finite() && *v >= 0.0)
            .map(|v| v as u64)
    })
}

/// Parse `nvidia-smi --query-gpu=index,uuid,name,compute_cap,memory.total,memory.free,pci.bus_id,driver_version --format=csv,noheader,nounits`.
pub fn parse_nvidia_smi_csv(csv: &str, system_ram_bytes: Option<u64>) -> Vec<GpuTarget> {
    let mut gpus = Vec::new();
    for line in csv.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let cols: Vec<&str> = trimmed.split(',').map(str::trim).collect();
        if cols.len() < 6 {
            continue;
        }
        let Ok(index) = cols[0].parse::<usize>() else {
            continue;
        };
        let uuid = (!cols[1].is_empty() && !cols[1].eq_ignore_ascii_case("[n/a]"))
            .then(|| cols[1].to_string());
        let name = cols[2].to_string();
        let compute_cap = parse_compute_cap(cols[3]);
        let sm_arch = compute_cap.map(|(maj, min)| format!("sm_{maj}{min}"));
        let raw_total = parse_optional_u64(cols[4]);
        let vram_free_mib = parse_optional_u64(cols[5]);
        let pci_bus_id = cols
            .get(6)
            .copied()
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("[n/a]"))
            .map(ToString::to_string);
        let driver_version = cols
            .get(7)
            .copied()
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("[n/a]"))
            .map(ToString::to_string);

        let lower = name.to_ascii_lowercase();
        let unified_memory = raw_total.is_none()
            || lower.contains("gb10")
            || lower.contains("thor")
            || lower.contains("orin")
            || lower.contains("tegra");
        let vram_total_mib =
            raw_total.or_else(|| unified_memory.then_some(system_ram_bytes? / (1024 * 1024)));

        gpus.push(GpuTarget {
            backend: "cuda".to_string(),
            index,
            uuid,
            name,
            compute_cap,
            sm_arch,
            vram_total_mib,
            vram_free_mib,
            pci_bus_id,
            driver_version,
            unified_memory,
            visible_selector: Some(index.to_string()),
        });
    }
    gpus.sort_by_key(|g| g.index);
    gpus
}

fn is_heterogeneous(gpus: &[GpuTarget]) -> bool {
    let cuda: Vec<&GpuTarget> = gpus.iter().filter(|g| g.backend == "cuda").collect();
    if cuda.len() < 2 {
        return false;
    }
    let sms: HashSet<&Option<String>> = cuda.iter().map(|g| &g.sm_arch).collect();
    let unified_flags: HashSet<bool> = cuda.iter().map(|g| g.unified_memory).collect();
    sms.len() > 1 || unified_flags.len() > 1
}

fn detect_gpus_from_host(system: &SystemInfo) -> Vec<GpuTarget> {
    // 1. NVIDIA CUDA via nvidia-smi (PCI bus order matches CUDA_DEVICE_ORDER=PCI_BUS_ID).
    for bin in ["nvidia-smi", "nvidia-smi.exe"] {
        if let Some(out) = cmd_stdout(
            bin,
            &[
                "--query-gpu=index,uuid,name,compute_cap,memory.total,memory.free,pci.bus_id,driver_version",
                "--format=csv,noheader,nounits",
            ],
        ) {
            let mut gpus = parse_nvidia_smi_csv(&out, Some(system.memory.total_bytes));
            for g in &mut gpus {
                if g.unified_memory && g.vram_free_mib.is_none() {
                    g.vram_free_mib = Some(system.memory.available_bytes / (1024 * 1024));
                }
            }
            if !gpus.is_empty() {
                return gpus;
            }
        }
    }

    // 2. Apple Metal via SystemInfo or macOS arm64.
    let metal: Vec<_> = system
        .devices
        .iter()
        .filter(|d| d.kind == "metal")
        .collect();
    if !metal.is_empty() {
        let fallback_name = system
            .cpu
            .brand
            .clone()
            .unwrap_or_else(|| "Apple Silicon GPU".to_string());
        return metal
            .into_iter()
            .enumerate()
            .map(|(i, d)| GpuTarget {
                backend: "metal".to_string(),
                index: d.ordinal.unwrap_or(i),
                uuid: None,
                name: d.name.clone().unwrap_or_else(|| fallback_name.clone()),
                compute_cap: None,
                sm_arch: None,
                vram_total_mib: d.total_memory_bytes.map(|b| b / (1024 * 1024)),
                vram_free_mib: d.available_memory_bytes.map(|b| b / (1024 * 1024)),
                pci_bus_id: None,
                driver_version: None,
                unified_memory: d.unified_memory.unwrap_or(true),
                visible_selector: None,
            })
            .collect();
    }
    if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        return vec![GpuTarget {
            backend: "metal".to_string(),
            index: 0,
            uuid: None,
            name: system
                .cpu
                .brand
                .clone()
                .unwrap_or_else(|| "Apple Silicon GPU".to_string()),
            compute_cap: None,
            sm_arch: None,
            vram_total_mib: Some(system.memory.total_bytes / (1024 * 1024)),
            vram_free_mib: Some(system.memory.available_bytes / (1024 * 1024)),
            pci_bus_id: None,
            driver_version: None,
            unified_memory: true,
            visible_selector: None,
        }];
    }

    // 3. AMD ROCm via offload-arch / rocminfo.
    if let Some(gfx) = detect_rocm_gfx() {
        return vec![GpuTarget {
            backend: "rocm".to_string(),
            index: 0,
            uuid: None,
            name: format!("AMD ROCm GPU ({gfx})"),
            compute_cap: None,
            sm_arch: Some(gfx),
            vram_total_mib: None,
            vram_free_mib: None,
            pci_bus_id: None,
            driver_version: None,
            unified_memory: false,
            visible_selector: Some("0".to_string()),
        }];
    }

    // 4. Vulkan devices reported by SystemInfo or vulkaninfo.
    let vulkan: Vec<_> = system
        .devices
        .iter()
        .filter(|d| d.kind == "vulkan")
        .collect();
    if !vulkan.is_empty() {
        return vulkan
            .into_iter()
            .enumerate()
            .map(|(i, d)| GpuTarget {
                backend: "vulkan".to_string(),
                index: d.ordinal.unwrap_or(i),
                uuid: None,
                name: d
                    .name
                    .clone()
                    .unwrap_or_else(|| format!("Vulkan GPU {}", i)),
                compute_cap: None,
                sm_arch: None,
                vram_total_mib: d.total_memory_bytes.map(|b| b / (1024 * 1024)),
                vram_free_mib: d.available_memory_bytes.map(|b| b / (1024 * 1024)),
                pci_bus_id: None,
                driver_version: None,
                unified_memory: d.unified_memory.unwrap_or(false),
                visible_selector: None,
            })
            .collect();
    }

    Vec::new()
}

fn detect_rocm_gfx() -> Option<String> {
    if let Some(out) = cmd_stdout("offload-arch", &[]) {
        if let Some(first) = out.lines().map(str::trim).find(|l| l.starts_with("gfx")) {
            return Some(first.to_string());
        }
    }
    let out = cmd_stdout("rocminfo", &[]).or_else(|| cmd_stdout("/opt/rocm/bin/rocminfo", &[]))?;
    for line in out.lines() {
        if let Some(pos) = line.find("gfx") {
            let token: String = line[pos..]
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric())
                .collect();
            if token.len() > 3 {
                return Some(token);
            }
        }
    }
    None
}

pub fn collect_hardware_inventory() -> HardwareInventory {
    let system = collect_system_info();
    let gpus = detect_gpus_from_host(&system);
    let heterogeneous_gpus = is_heterogeneous(&gpus);
    HardwareInventory {
        os: std::env::consts::OS.to_string(),
        arch: std::env::consts::ARCH.to_string(),
        cpu_brand: system.cpu.brand.unwrap_or_else(|| "unknown".to_string()),
        logical_cores: system.cpu.logical_cores,
        ram_total_bytes: system.memory.total_bytes,
        compiled_features: current_compiled_features(),
        gpus,
        heterogeneous_gpus,
    }
}

/// Select GPU targets from `inventory` according to `--gpus primary|all|<comma-list>`.
///
/// On heterogeneous CUDA hosts (e.g. IGX Thor `sm_110` unified + RTX PRO 6000 `sm_120` discrete),
/// `primary` prefers the highest-VRAM discrete GPU so single-GPU tuning runs on the flagship PCIe
/// card while `all` evaluates each GPU independently without cross-architecture tensor parallelism.
pub fn resolve_gpu_targets(
    inventory: &HardwareInventory,
    selector: &str,
) -> Result<Vec<GpuTarget>> {
    let trimmed = selector.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("primary") {
        if inventory.gpus.is_empty() {
            return Ok(vec![GpuTarget {
                backend: "cpu".to_string(),
                index: 0,
                uuid: None,
                name: format!("CPU ({})", inventory.cpu_brand),
                compute_cap: None,
                sm_arch: None,
                vram_total_mib: Some(inventory.ram_total_bytes / (1024 * 1024)),
                vram_free_mib: None,
                pci_bus_id: None,
                driver_version: None,
                unified_memory: true,
                visible_selector: None,
            }]);
        }
        let best = inventory
            .gpus
            .iter()
            .max_by_key(|g| {
                let discrete_rank = u8::from(!g.unified_memory);
                let vram = g.vram_total_mib.unwrap_or(0);
                let cap = g.compute_cap.unwrap_or((0, 0));
                (discrete_rank, cap, vram, std::cmp::Reverse(g.index))
            })
            .cloned()
            .unwrap();
        return Ok(vec![best]);
    }

    if trimmed.eq_ignore_ascii_case("all") {
        if inventory.gpus.is_empty() {
            return resolve_gpu_targets(inventory, "primary");
        }
        return Ok(inventory.gpus.clone());
    }

    let mut chosen = Vec::new();
    for token in trimmed.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        if let Some(matched) = inventory.gpus.iter().find(|g| {
            g.index.to_string() == token
                || g.uuid
                    .as_deref()
                    .is_some_and(|u| u.eq_ignore_ascii_case(token) || u.starts_with(token))
                || g.pci_bus_id
                    .as_deref()
                    .is_some_and(|p| p.eq_ignore_ascii_case(token))
        }) {
            chosen.push(matched.clone());
        } else {
            // Allow synthetic GPU binding (e.g. dry-run planning for another host or explicit UUID).
            let parsed_idx = token.parse::<usize>().unwrap_or(chosen.len());
            chosen.push(GpuTarget {
                backend: "cuda".to_string(),
                index: parsed_idx,
                uuid: token.starts_with("GPU-").then(|| token.to_string()),
                name: format!("Explicit GPU ({token})"),
                compute_cap: None,
                sm_arch: None,
                vram_total_mib: None,
                vram_free_mib: None,
                pci_bus_id: None,
                driver_version: None,
                unified_memory: false,
                visible_selector: Some(token.to_string()),
            });
        }
    }

    if chosen.is_empty() {
        bail!("--gpus `{selector}` did not resolve any GPU targets");
    }
    Ok(chosen)
}

// ----------------------------------------------------------------------------
// Resolved sweep plan & matrix expansion
// ----------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ResolvedWorkload {
    pub batches: Vec<usize>,
    pub prefix_tokens: usize,
    pub long_prompt_tokens: usize,
    pub max_tokens: usize,
    pub b1_iters: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ScoringWeights {
    pub objective: ScoringObjective,
    pub b1_decode: f64,
    pub batch_agg: f64,
    pub ttft: f64,
    pub prefix_cache: f64,
    pub stall: f64,
}

impl ScoringWeights {
    pub fn from_objective(obj: ScoringObjective) -> Self {
        match obj {
            ScoringObjective::Balanced => Self {
                objective: obj,
                b1_decode: 0.25,
                batch_agg: 0.30,
                ttft: 0.15,
                prefix_cache: 0.15,
                stall: 0.15,
            },
            ScoringObjective::CodingAgent => Self {
                objective: obj,
                b1_decode: 0.30,
                batch_agg: 0.20,
                ttft: 0.20,
                prefix_cache: 0.15,
                stall: 0.15,
            },
            ScoringObjective::Latency => Self {
                objective: obj,
                b1_decode: 0.40,
                batch_agg: 0.10,
                ttft: 0.30,
                prefix_cache: 0.10,
                stall: 0.10,
            },
            ScoringObjective::Throughput => Self {
                objective: obj,
                b1_decode: 0.10,
                batch_agg: 0.55,
                ttft: 0.10,
                prefix_cache: 0.15,
                stall: 0.10,
            },
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MatrixPoint {
    pub name: String,
    pub gpu: GpuTarget,
    pub loops: usize,
    pub kv_cache: String,
    pub prefill_chunk: usize,
    pub decode_share: f64,
    pub dflash: DflashMode,
    pub dflash_model: Option<String>,
    pub max_seqs: usize,
    pub spawn_env: BTreeMap<String, String>,
    pub spawn_args: Vec<String>,
    pub serve_command: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ResolvedSweepPlan {
    pub model_id: String,
    pub model_kind: String,
    pub binary: String,
    pub preset: Option<TunePreset>,
    pub gpus_selector: String,
    pub parallel_gpus: bool,
    pub startup_timeout_secs: u64,
    pub workload: ResolvedWorkload,
    pub scoring: ScoringWeights,
    pub gpu_targets: Vec<GpuTarget>,
    pub points: Vec<MatrixPoint>,
}

fn default_kv_for_inventory(inventory: &HardwareInventory) -> String {
    if inventory.gpus.iter().any(|g| g.backend == "cuda") {
        "f8e4m3".to_string()
    } else {
        "auto".to_string()
    }
}

fn extract_model_forward_args(model_type: &ModelType) -> (String, String, Vec<String>) {
    let mut forwarded = Vec::new();
    let kind = model_kind(model_type).to_string();
    let model_id = match model_type {
        ModelType::Auto {
            model,
            format,
            quantization,
            device,
            ..
        }
        | ModelType::Text {
            model,
            format,
            quantization,
            device,
            ..
        }
        | ModelType::Multimodal {
            model,
            format,
            quantization,
            device,
            ..
        } => {
            if let Some(ref tok) = model.tokenizer {
                forwarded.push("--tokenizer".to_string());
                forwarded.push(tok.display().to_string());
            }
            if let Some(ref qf) = format.quantized_file {
                forwarded.push("-f".to_string());
                forwarded.push(qf.clone());
            }
            if let Some(ref tmid) = format.tok_model_id {
                forwarded.push("--tok-model-id".to_string());
                forwarded.push(tmid.clone());
            }
            if let Some(ref quant) = quantization.quant {
                forwarded.push("--quant".to_string());
                forwarded.push(quant.clone());
            } else if let Some(ref isq) = quantization.in_situ_quant {
                forwarded.push("--isq".to_string());
                forwarded.push(isq.clone());
            }
            if device.cpu {
                forwarded.push("--cpu".to_string());
            }
            model.model_id.clone()
        }
        ModelType::Diffusion { model, .. }
        | ModelType::Speech { model, .. }
        | ModelType::Embedding { model, .. } => model.model_id.clone(),
        ModelType::Animation { model_id, .. } => model_id.clone(),
    };
    (model_id, kind, forwarded)
}

fn shell_quote(s: &str) -> String {
    if s.is_empty()
        || s.bytes().any(|b| {
            !(b.is_ascii_alphanumeric()
                || matches!(b, b'/' | b'.' | b'-' | b'_' | b':' | b'=' | b','))
        })
    {
        format!("'{}'", s.replace('\'', "'\"'\"'"))
    } else {
        s.to_string()
    }
}

fn build_point(
    custom_name: Option<String>,
    gpu: GpuTarget,
    loops: usize,
    kv_cache: String,
    prefill_chunk: usize,
    decode_share: f64,
    dflash: DflashMode,
    dflash_model: Option<String>,
    model_id: &str,
    binary: &str,
    max_seqs: usize,
    forwarded_model_args: &[String],
    extra_serve_args: &[String],
) -> MatrixPoint {
    let share_tag = format!("{:02}", (decode_share * 100.0).round() as usize);
    let dflash_tag = match dflash {
        DflashMode::Off => "nodflash",
        DflashMode::On => "dflash",
    };
    let name = custom_name.unwrap_or_else(|| {
        format!(
            "{}-{}pass-{}-c{}-s{}-{}",
            gpu.short_label().replace(':', "-"),
            loops,
            kv_cache,
            prefill_chunk,
            share_tag,
            dflash_tag
        )
    });

    let mut spawn_env = BTreeMap::new();
    // Always enforce PCI bus order so CUDA_VISIBLE_DEVICES matches nvidia-smi index.
    spawn_env.insert("CUDA_DEVICE_ORDER".to_string(), "PCI_BUS_ID".to_string());
    if let Some(ref sel) = gpu.visible_selector {
        match gpu.backend.as_str() {
            "cuda" => {
                spawn_env.insert("CUDA_VISIBLE_DEVICES".to_string(), sel.clone());
            }
            "rocm" => {
                spawn_env.insert("HIP_VISIBLE_DEVICES".to_string(), sel.clone());
                spawn_env.insert("ROCR_VISIBLE_DEVICES".to_string(), sel.clone());
            }
            _ => {}
        }
    }
    let share_str = format!("{decode_share:.2}");
    spawn_env.insert("HANZO_DECODE_SHARE".to_string(), share_str.clone());
    spawn_env.insert("ENGINE_DECODE_SHARE".to_string(), share_str);

    let mut core_args = vec![
        "serve".to_string(),
        "-m".to_string(),
        model_id.to_string(),
        "--num-loops".to_string(),
        loops.to_string(),
        "--pa-cache-type".to_string(),
        kv_cache.clone(),
        "--prefill-chunk-size".to_string(),
        prefill_chunk.to_string(),
        "--max-seqs".to_string(),
        max_seqs.to_string(),
    ];
    match dflash {
        DflashMode::Off => core_args.push("--no-dflash".to_string()),
        DflashMode::On => {
            if let Some(ref dm) = dflash_model {
                core_args.push("--dflash".to_string());
                core_args.push(dm.clone());
            }
        }
    }
    core_args.extend(forwarded_model_args.iter().cloned());
    core_args.extend(extra_serve_args.iter().cloned());

    // Build production-ready command line (without ephemeral loopback flags).
    let env_prefix: Vec<String> = spawn_env
        .iter()
        .filter(|(k, _)| k.as_str() != "ENGINE_DECODE_SHARE")
        .map(|(k, v)| format!("{k}={}", shell_quote(v)))
        .collect();
    let display_bin = Path::new(binary)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("hanzo-engine");
    let quoted_args: Vec<String> = core_args.iter().map(|a| shell_quote(a)).collect();
    let serve_command = format!(
        "{} {} {}",
        env_prefix.join(" "),
        shell_quote(display_bin),
        quoted_args.join(" ")
    );

    MatrixPoint {
        name,
        gpu,
        loops,
        kv_cache,
        prefill_chunk,
        decode_share,
        dflash,
        dflash_model,
        max_seqs,
        spawn_env,
        spawn_args: core_args,
        serve_command,
    }
}

/// Resolve defaults -> preset -> TOML spec -> CLI overrides into an executable `ResolvedSweepPlan`.
pub fn resolve_sweep_plan(
    model_type: Option<&ModelType>,
    profile: TuneProfileArg,
    args: &TuneSweepArgs,
    spec: Option<&TuneSpecFile>,
    inventory: &HardwareInventory,
) -> Result<ResolvedSweepPlan> {
    let default_kv = default_kv_for_inventory(inventory);

    let (cli_model_id, model_kind, forwarded_model_args) = match model_type {
        Some(mt) => {
            let (id, kind, fwd) = extract_model_forward_args(mt);
            (Some(id), kind, fwd)
        }
        None => (None, "auto".to_string(), Vec::new()),
    };

    let model_id = cli_model_id
        .or_else(|| spec.and_then(|s| s.model.clone()))
        .ok_or_else(|| {
            anyhow::anyhow!("--model-id (-m) is required unless `model = ...` is set in --spec")
        })?;

    let preset = args.preset.or_else(|| spec.and_then(|s| s.preset));

    // Step 1: Defaults / Preset baseline.
    let (mut loops, mut kv_cache, mut prefill_chunks, mut decode_shares, mut dflash) = match preset
    {
        Some(TunePreset::Quick) => (
            vec![1],
            vec![default_kv.clone()],
            vec![4096],
            vec![0.5],
            vec![DflashMode::Off],
        ),
        Some(TunePreset::CodingAgent) => (
            vec![1],
            vec![default_kv.clone()],
            vec![2048, 4096],
            vec![0.5, 0.7],
            vec![DflashMode::Off, DflashMode::On],
        ),
        Some(TunePreset::Throughput) => (
            vec![1],
            if default_kv == "f8e4m3" {
                vec!["f8e4m3".to_string(), "auto".to_string()]
            } else {
                vec!["auto".to_string()]
            },
            vec![4096, 8192],
            vec![0.5],
            vec![DflashMode::Off],
        ),
        Some(TunePreset::Full) => (
            vec![1, 3],
            if default_kv == "f8e4m3" {
                vec!["f8e4m3".to_string(), "auto".to_string()]
            } else {
                vec!["auto".to_string()]
            },
            vec![2048, 4096, 8192],
            vec![0.5, 0.7],
            vec![DflashMode::Off, DflashMode::On],
        ),
        None => (
            vec![1],
            vec![default_kv.clone()],
            vec![4096],
            vec![0.5],
            vec![DflashMode::Off],
        ),
    };

    let (mut batches, mut prefix_tokens, mut long_prompt_tokens, mut max_tokens, mut b1_iters) =
        match preset {
            Some(TunePreset::Quick) => (vec![1, 8], 4096usize, 8192usize, 128usize, 2usize),
            Some(TunePreset::CodingAgent) => {
                (vec![1, 4, 8], 32768usize, 32768usize, 256usize, 3usize)
            }
            Some(TunePreset::Throughput) => {
                (vec![1, 8, 16, 24], 16384usize, 32768usize, 256usize, 3usize)
            }
            Some(TunePreset::Full) => (
                vec![1, 4, 8, 16, 24],
                32768usize,
                32768usize,
                256usize,
                3usize,
            ),
            None => (vec![1, 8, 16, 24], 32768usize, 32768usize, 256usize, 3usize),
        };

    let mut objective = match preset {
        Some(TunePreset::CodingAgent) => ScoringObjective::CodingAgent,
        Some(TunePreset::Throughput) => ScoringObjective::Throughput,
        _ => match profile {
            TuneProfileArg::Fast => ScoringObjective::Latency,
            TuneProfileArg::Quality => ScoringObjective::CodingAgent,
            TuneProfileArg::Balanced => ScoringObjective::Balanced,
        },
    };

    let mut gpus_selector = "primary".to_string();
    let mut dflash_model: Option<String> = None;
    let mut parallel_gpus = false;
    let mut startup_timeout_secs = 300u64;
    let mut extra_serve_args: Vec<String> = Vec::new();
    let mut explicit_configs: Vec<ExplicitConfigSpec> = Vec::new();

    // Step 2: Apply TOML spec overrides.
    if let Some(s) = spec {
        if let Some(ref g) = s.gpus {
            gpus_selector = g.clone();
        }
        if let Some(ref dm) = s.dflash_model {
            dflash_model = Some(dm.clone());
        }
        if let Some(pg) = s.parallel_gpus {
            parallel_gpus = pg;
        }
        if let Some(t) = s.startup_timeout_secs {
            startup_timeout_secs = t;
        }
        extra_serve_args.extend(s.extra_serve_args.iter().cloned());

        if let Some(ref v) = s.matrix.loops {
            loops = v.clone();
        }
        if let Some(ref v) = s.matrix.kv_cache {
            kv_cache = v.clone();
        }
        if let Some(ref v) = s.matrix.prefill_chunks {
            prefill_chunks = v.clone();
        }
        if let Some(ref v) = s.matrix.decode_shares {
            decode_shares = v.clone();
        }
        if let Some(ref v) = s.matrix.dflash {
            dflash = v.clone();
        }
        if let Some(ref v) = s.workload.batches {
            batches = v.clone();
        }
        if let Some(v) = s.workload.prefix_tokens {
            prefix_tokens = v;
        }
        if let Some(v) = s.workload.long_prompt_tokens {
            long_prompt_tokens = v;
        }
        if let Some(v) = s.workload.max_tokens {
            max_tokens = v;
        }
        if let Some(v) = s.workload.b1_iters {
            b1_iters = v;
        }
        if let Some(obj) = s.scoring.objective {
            objective = obj;
        }
        explicit_configs = s.configs.clone();
    }

    // Step 3: Apply CLI overrides.
    if let Some(ref v) = args.loops {
        loops = v.clone();
    }
    if let Some(ref v) = args.kv_cache {
        kv_cache = v.clone();
    }
    if let Some(ref v) = args.prefill_chunks {
        prefill_chunks = v.clone();
    }
    if let Some(ref v) = args.decode_shares {
        decode_shares = v.clone();
    }
    if let Some(ref v) = args.dflash {
        dflash = v.clone();
    }
    if let Some(ref dm) = args.dflash_model {
        dflash_model = Some(dm.clone());
    }
    if let Some(ref v) = args.batches {
        batches = v.clone();
    }
    if let Some(v) = args.prefix_tokens {
        prefix_tokens = v;
    }
    if let Some(v) = args.long_prompt_tokens {
        long_prompt_tokens = v;
    }
    if let Some(v) = args.max_tokens {
        max_tokens = v;
    }
    if let Some(v) = args.b1_iters {
        b1_iters = v;
    }
    if let Some(ref g) = args.gpus {
        gpus_selector = g.clone();
    }
    if args.parallel_gpus {
        parallel_gpus = true;
    }
    if let Some(t) = args.startup_timeout {
        startup_timeout_secs = t;
    }
    extra_serve_args.extend(args.extra_serve_args.iter().cloned());

    // Validate matrix dimensions.
    if loops.iter().any(|&l| l == 0) {
        bail!("--loops values must be >= 1");
    }
    for kv in &kv_cache {
        kv.parse::<hanzo_engine::PagedCacheType>()
            .map_err(|e| anyhow::anyhow!("invalid --kv-cache `{kv}`: {e}"))?;
    }
    if prefill_chunks.iter().any(|&c| c == 0) {
        bail!("--prefill-chunks values must be >= 1");
    }
    if decode_shares
        .iter()
        .any(|&s| !s.is_finite() || s <= 0.0 || s > 1.0)
    {
        bail!("--decode-shares values must be in (0.0, 1.0]");
    }
    if batches.is_empty() || batches.iter().any(|&b| b == 0) {
        bail!("--batches must contain at least one positive integer");
    }
    if max_tokens == 0 {
        bail!("--max-tokens must be >= 1");
    }
    b1_iters = b1_iters.max(1);

    // Build scoring weights.
    let mut scoring = ScoringWeights::from_objective(objective);
    if let Some(s) = spec {
        if let Some(w) = s.scoring.b1_decode_weight {
            scoring.b1_decode = w;
        }
        if let Some(w) = s.scoring.batch_agg_weight {
            scoring.batch_agg = w;
        }
        if let Some(w) = s.scoring.ttft_weight {
            scoring.ttft = w;
        }
        if let Some(w) = s.scoring.prefix_cache_weight {
            scoring.prefix_cache = w;
        }
        if let Some(w) = s.scoring.stall_weight {
            scoring.stall = w;
        }
    }

    let gpu_targets = resolve_gpu_targets(inventory, &gpus_selector)?;
    if gpu_targets.len() > 1
        && (gpus_selector.eq_ignore_ascii_case("all")
            || matches!(preset, Some(TunePreset::Full | TunePreset::Throughput)))
    {
        parallel_gpus = true;
    }

    let max_seqs = batches.iter().copied().max().unwrap_or(1).max(32);
    let binary = match &args.binary {
        Some(p) => p.display().to_string(),
        None => std::env::current_exe()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|_| "hanzo-engine".to_string()),
    };

    let mut points = Vec::new();
    let mut seen = HashSet::new();

    if !explicit_configs.is_empty() {
        for cfg in &explicit_configs {
            cfg.kv_cache
                .parse::<hanzo_engine::PagedCacheType>()
                .map_err(|e| {
                    anyhow::anyhow!("invalid kv_cache `{}` in [[configs]]: {e}", cfg.kv_cache)
                })?;
            let target_gpus = match &cfg.gpu {
                Some(sel) => resolve_gpu_targets(inventory, sel)?,
                None => vec![gpu_targets[0].clone()],
            };
            for gpu in target_gpus {
                let key = (
                    gpu.backend.clone(),
                    gpu.index,
                    gpu.visible_selector.clone(),
                    cfg.loops,
                    cfg.kv_cache.clone(),
                    cfg.prefill_chunk,
                    (cfg.decode_share * 1000.0).round() as i64,
                    cfg.dflash,
                );
                if seen.insert(key) {
                    points.push(build_point(
                        Some(cfg.name.clone()),
                        gpu,
                        cfg.loops,
                        cfg.kv_cache.clone(),
                        cfg.prefill_chunk,
                        cfg.decode_share,
                        cfg.dflash,
                        dflash_model.clone(),
                        &model_id,
                        &binary,
                        max_seqs,
                        &forwarded_model_args,
                        &extra_serve_args,
                    ));
                }
            }
        }
    } else {
        for gpu in &gpu_targets {
            for &lp in &loops {
                for kv in &kv_cache {
                    for &chunk in &prefill_chunks {
                        for &share in &decode_shares {
                            for &df in &dflash {
                                let key = (
                                    gpu.backend.clone(),
                                    gpu.index,
                                    gpu.visible_selector.clone(),
                                    lp,
                                    kv.clone(),
                                    chunk,
                                    (share * 1000.0).round() as i64,
                                    df,
                                );
                                if seen.insert(key) {
                                    points.push(build_point(
                                        None,
                                        gpu.clone(),
                                        lp,
                                        kv.clone(),
                                        chunk,
                                        share,
                                        df,
                                        dflash_model.clone(),
                                        &model_id,
                                        &binary,
                                        max_seqs,
                                        &forwarded_model_args,
                                        &extra_serve_args,
                                    ));
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    Ok(ResolvedSweepPlan {
        model_id,
        model_kind,
        binary,
        preset,
        gpus_selector,
        parallel_gpus,
        startup_timeout_secs,
        workload: ResolvedWorkload {
            batches,
            prefix_tokens,
            long_prompt_tokens,
            max_tokens,
            b1_iters,
        },
        scoring,
        gpu_targets,
        points,
    })
}

// ----------------------------------------------------------------------------
// Self-spawning managed server lifecycle (Drop + SIGTERM/SIGKILL + Ctrl-C)
// ----------------------------------------------------------------------------

fn pick_ephemeral_port() -> Result<u16> {
    let listener = std::net::TcpListener::bind("127.0.0.1:0")
        .context("failed to bind ephemeral loopback port")?;
    Ok(listener.local_addr()?.port())
}

struct ManagedServer {
    child: tokio::process::Child,
    port: u16,
    stderr_tail: Arc<Mutex<Vec<String>>>,
}

impl ManagedServer {
    async fn spawn(
        binary: &str,
        point: &MatrixPoint,
        startup_timeout_secs: u64,
        client: &reqwest::Client,
    ) -> Result<Self> {
        let port = pick_ephemeral_port()?;
        let mut cmd = tokio::process::Command::new(binary);
        cmd.args(&point.spawn_args)
            .args([
                "--host",
                "127.0.0.1",
                "--port",
                &port.to_string(),
                "--no-ui",
                "--no-advertise",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        for (k, v) in &point.spawn_env {
            cmd.env(k, v);
        }

        let mut child = cmd
            .spawn()
            .with_context(|| format!("failed to spawn `{binary}` for config `{}`", point.name))?;

        let stderr_tail: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        if let Some(stderr) = child.stderr.take() {
            let tail = Arc::clone(&stderr_tail);
            tokio::spawn(async move {
                let mut lines = BufReader::new(stderr).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    if let Ok(mut guard) = tail.lock() {
                        if guard.len() >= 40 {
                            guard.remove(0);
                        }
                        guard.push(line);
                    }
                }
            });
        }

        let mut server = Self {
            child,
            port,
            stderr_tail,
        };
        server.wait_ready(startup_timeout_secs, client).await?;
        Ok(server)
    }

    fn base_url(&self) -> String {
        format!("http://127.0.0.1:{}", self.port)
    }

    fn stderr_summary(&self) -> String {
        self.stderr_tail
            .lock()
            .map(|g| g.join("\n"))
            .unwrap_or_default()
    }

    async fn wait_ready(&mut self, timeout_secs: u64, client: &reqwest::Client) -> Result<()> {
        let deadline = Instant::now() + Duration::from_secs(timeout_secs);
        let health_url = format!("{}/health", self.base_url());
        let models_url = format!("{}/v1/models", self.base_url());

        loop {
            if let Some(status) = self.child.try_wait()? {
                bail!(
                    "spawned server exited early ({status}) before becoming ready:\n{}",
                    self.stderr_summary()
                );
            }
            if let Ok(resp) = client
                .get(&health_url)
                .timeout(Duration::from_secs(2))
                .send()
                .await
            {
                if resp.status().is_success() {
                    return Ok(());
                }
            }
            if let Ok(resp) = client
                .get(&models_url)
                .timeout(Duration::from_secs(2))
                .send()
                .await
            {
                if resp.status().is_success() {
                    return Ok(());
                }
            }
            if Instant::now() >= deadline {
                bail!(
                    "timed out after {timeout_secs}s waiting for server on port {}:\n{}",
                    self.port,
                    self.stderr_summary()
                );
            }
            tokio::select! {
                _ = tokio::time::sleep(Duration::from_millis(500)) => {}
                _ = tokio::signal::ctrl_c() => {
                    self.shutdown().await;
                    bail!("interrupted by Ctrl-C while waiting for server startup");
                }
            }
        }
    }

    async fn shutdown(&mut self) {
        #[cfg(unix)]
        if let Some(pid) = self.child.id() {
            // SAFETY: libc::kill sends SIGTERM to our own child PID before waiting.
            unsafe {
                libc::kill(pid as libc::pid_t, libc::SIGTERM);
            }
            let wait_res = tokio::time::timeout(Duration::from_secs(5), self.child.wait()).await;
            if wait_res.is_ok() {
                return;
            }
        }
        let _ = self.child.kill().await;
        let _ = self.child.wait().await;
    }
}

impl Drop for ManagedServer {
    fn drop(&mut self) {
        let _ = self.child.start_kill();
    }
}

// ----------------------------------------------------------------------------
// Native async SSE streaming client, statistics & workload runners
// ----------------------------------------------------------------------------

const PROMPT_FILLER: &str = "The bandwidth of a decode step is the primary bottleneck in modern \
autoregressive inference; every token read moves model weights and paged KV blocks across HBM \
while tensor cores wait for memory transfers to complete. ";

/// Build a deterministic prompt calibrated to approximately `target_tokens` tokens.
pub fn build_calibrated_prompt(target_tokens: usize, nonce: &str, suffix: &str) -> String {
    if target_tokens == 0 {
        return format!("Session {nonce}. {suffix}");
    }
    // PROMPT_FILLER is ~41 BPE tokens (~31 words * ~1.32 tok/word).
    const FILLER_TOKENS: usize = 41;
    let reps = (target_tokens / FILLER_TOKENS).max(1);
    let mut out =
        String::with_capacity(reps * PROMPT_FILLER.len() + nonce.len() + suffix.len() + 32);
    out.push_str("Session ");
    out.push_str(nonce);
    out.push_str(". ");
    for _ in 0..reps {
        out.push_str(PROMPT_FILLER);
    }
    out.push_str("\n\n");
    out.push_str(suffix);
    out
}

#[derive(Clone, Debug, Default)]
pub struct SseDeltaEvent {
    pub has_token: bool,
    pub prompt_tokens: Option<usize>,
    pub completion_tokens: Option<usize>,
    pub done: bool,
}

/// Parse one raw SSE line (`data: {...}` or `data: [DONE]`). Returns `None` for non-data lines.
pub fn parse_sse_line(line: &str) -> Result<Option<SseDeltaEvent>> {
    let trimmed = line.trim();
    if trimmed.is_empty() || trimmed.starts_with(':') {
        return Ok(None);
    }
    let Some(payload) = trimmed.strip_prefix("data:") else {
        return Ok(None);
    };
    let payload = payload.trim();
    if payload == "[DONE]" {
        return Ok(Some(SseDeltaEvent {
            done: true,
            ..Default::default()
        }));
    }
    let obj: Value = serde_json::from_str(payload)
        .with_context(|| format!("invalid JSON in SSE chunk: {payload}"))?;

    let mut has_token = false;
    if let Some(choices) = obj.get("choices").and_then(Value::as_array) {
        for choice in choices {
            if let Some(delta) = choice.get("delta") {
                for field in ["content", "reasoning", "reasoning_content"] {
                    if delta
                        .get(field)
                        .and_then(Value::as_str)
                        .is_some_and(|s| !s.is_empty())
                    {
                        has_token = true;
                        break;
                    }
                }
                if !has_token
                    && delta
                        .get("tool_calls")
                        .and_then(Value::as_array)
                        .is_some_and(|arr| !arr.is_empty())
                {
                    has_token = true;
                }
            }
        }
    }

    let usage = obj.get("usage");
    let prompt_tokens = usage
        .and_then(|u| u.get("prompt_tokens"))
        .and_then(Value::as_u64)
        .map(|v| v as usize);
    let completion_tokens = usage
        .and_then(|u| u.get("completion_tokens"))
        .and_then(Value::as_u64)
        .map(|v| v as usize);

    Ok(Some(SseDeltaEvent {
        has_token,
        prompt_tokens,
        completion_tokens,
        done: false,
    }))
}

/// Compute percentile `q` in `[0.0, 1.0]` using nearest-rank interpolation.
pub fn percentile(values: &[f64], q: f64) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    let mut ordered = values.to_vec();
    ordered.sort_by(|a, b| a.total_cmp(b));
    let idx = ((ordered.len() - 1) as f64 * q.clamp(0.0, 1.0)).round() as usize;
    Some(ordered[idx.min(ordered.len() - 1)])
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StreamSample {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub token_chunks: usize,
    pub ttft_ms: f64,
    pub prefill_tps: f64,
    pub decode_s: f64,
    pub decode_tps: f64,
    pub itl_p50_ms: Option<f64>,
    pub itl_p95_ms: Option<f64>,
    pub itl_p99_ms: Option<f64>,
    pub itl_max_ms: Option<f64>,
    #[serde(skip)]
    pub first_token_at: Option<Instant>,
    #[serde(skip)]
    pub last_token_at: Option<Instant>,
}

pub fn summarize_stream_timings(
    sent_at: Instant,
    chunk_times: &[Instant],
    prompt_tokens: usize,
    completion_tokens: usize,
) -> Result<StreamSample> {
    if chunk_times.is_empty() {
        bail!("stream completed with zero token chunks");
    }
    let first = chunk_times[0];
    let last = *chunk_times.last().unwrap();
    let ttft_s = (first - sent_at).as_secs_f64().max(1e-6);
    let decode_s = (last - first).as_secs_f64();
    let effective_comp = completion_tokens.max(chunk_times.len());
    let decode_tps = if effective_comp > 1 && decode_s > 0.0 {
        (effective_comp - 1) as f64 / decode_s
    } else if decode_s > 0.0 {
        effective_comp as f64 / decode_s
    } else {
        0.0
    };
    let prefill_tps = prompt_tokens as f64 / ttft_s;

    let gaps_ms: Vec<f64> = chunk_times
        .windows(2)
        .map(|w| (w[1] - w[0]).as_secs_f64() * 1000.0)
        .collect();

    Ok(StreamSample {
        prompt_tokens,
        completion_tokens: effective_comp,
        token_chunks: chunk_times.len(),
        ttft_ms: ttft_s * 1000.0,
        prefill_tps,
        decode_s,
        decode_tps,
        itl_p50_ms: percentile(&gaps_ms, 0.50),
        itl_p95_ms: percentile(&gaps_ms, 0.95),
        itl_p99_ms: percentile(&gaps_ms, 0.99),
        itl_max_ms: gaps_ms.iter().copied().reduce(f64::max),
        first_token_at: Some(first),
        last_token_at: Some(last),
    })
}

pub async fn discover_served_model(
    client: &reqwest::Client,
    base_url: &str,
    fallback: &str,
) -> String {
    let url = format!("{}/v1/models", base_url.trim_end_matches('/'));
    let Ok(resp) = client
        .get(&url)
        .timeout(Duration::from_secs(10))
        .send()
        .await
    else {
        return fallback.to_string();
    };
    let Ok(body) = resp.text().await else {
        return fallback.to_string();
    };
    let Ok(val) = serde_json::from_str::<Value>(&body) else {
        return fallback.to_string();
    };
    val.get("data")
        .and_then(Value::as_array)
        .and_then(|arr| arr.first())
        .and_then(|item| item.get("id"))
        .and_then(Value::as_str)
        .map(ToString::to_string)
        .unwrap_or_else(|| fallback.to_string())
}

pub async fn stream_chat_completion(
    client: &reqwest::Client,
    base_url: &str,
    model: &str,
    prompt: &str,
    max_tokens: usize,
    estimated_prompt_tokens: usize,
    mut on_first_token: Option<oneshot::Sender<()>>,
) -> Result<StreamSample> {
    let url = format!("{}/v1/chat/completions", base_url.trim_end_matches('/'));
    let body = json!({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": true,
        "stream_options": {"include_usage": true},
    });

    let sent_at = Instant::now();
    let mut resp = client
        .post(&url)
        .header("content-type", "application/json")
        .body(body.to_string())
        .send()
        .await
        .with_context(|| format!("POST {url} failed"))?
        .error_for_status()
        .with_context(|| format!("POST {url} returned non-2xx"))?;

    let mut buffer = String::new();
    let mut chunk_times = Vec::new();
    let mut prompt_tokens = estimated_prompt_tokens;
    let mut completion_tokens = 0usize;
    let mut done = false;

    while !done {
        let Some(bytes) = resp.chunk().await? else {
            break;
        };
        buffer.push_str(&String::from_utf8_lossy(&bytes));
        while let Some(pos) = buffer.find('\n') {
            let line = buffer[..pos].to_string();
            buffer.drain(..=pos);
            if let Some(ev) = parse_sse_line(&line)? {
                let now = Instant::now();
                if let Some(pt) = ev.prompt_tokens {
                    prompt_tokens = pt;
                }
                if let Some(ct) = ev.completion_tokens {
                    completion_tokens = ct;
                }
                if ev.has_token {
                    if chunk_times.is_empty() {
                        if let Some(tx) = on_first_token.take() {
                            let _ = tx.send(());
                        }
                    }
                    chunk_times.push(now);
                }
                if ev.done {
                    done = true;
                    break;
                }
            }
        }
    }

    if !done && !buffer.trim().is_empty() {
        if let Some(ev) = parse_sse_line(&buffer)? {
            let now = Instant::now();
            if let Some(pt) = ev.prompt_tokens {
                prompt_tokens = pt;
            }
            if let Some(ct) = ev.completion_tokens {
                completion_tokens = ct;
            }
            if ev.has_token {
                chunk_times.push(now);
            }
        }
    }

    summarize_stream_timings(sent_at, &chunk_times, prompt_tokens, completion_tokens)
}

// ----------------------------------------------------------------------------
// Workload measurement structs & runners
// ----------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct B1Metrics {
    pub iters: usize,
    pub decode_tps_p50: f64,
    pub ttft_p50_ms: f64,
    pub ttft_p95_ms: f64,
    pub itl_p50_ms: Option<f64>,
    pub itl_p99_ms: Option<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BatchMetrics {
    pub batch_size: usize,
    pub streams_ok: usize,
    pub aggregate_decode_tps: f64,
    pub per_stream_decode_tps: f64,
    pub ttft_p50_ms: f64,
    pub ttft_p95_ms: f64,
    pub itl_p99_ms: Option<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PrefixCacheMetrics {
    pub prompt_tokens: usize,
    pub cold_ttft_ms: f64,
    pub warm_ttft_ms: f64,
    pub cache_hit_speedup: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LongPrefillStallMetrics {
    pub prompt_tokens: usize,
    pub prefill_ttft_ms: f64,
    pub prefill_tps: f64,
    pub active_decode_tps: f64,
    pub stall_p50_itl_ms: Option<f64>,
    pub stall_p99_itl_ms: Option<f64>,
    pub stall_max_itl_ms: Option<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PointBenchmarkResult {
    pub config: MatrixPoint,
    pub served_model: String,
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub b1: Option<B1Metrics>,
    #[serde(default)]
    pub batches: Vec<BatchMetrics>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prefix_cache: Option<PrefixCacheMetrics>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub long_prefill_stall: Option<LongPrefillStallMetrics>,
    pub score: f64,
    pub rank: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ParallelGpuEndpointResult {
    pub gpu: GpuTarget,
    pub streams_ok: usize,
    pub aggregate_decode_tps: f64,
    pub ttft_p50_ms: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ParallelMultiGpuResult {
    pub total_streams: usize,
    pub streams_ok: usize,
    pub combined_aggregate_decode_tps: f64,
    pub per_gpu: Vec<ParallelGpuEndpointResult>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TuneSweepReport {
    pub timestamp_utc: String,
    pub dry_run: bool,
    pub hardware: HardwareInventory,
    pub plan: ResolvedSweepPlan,
    pub results: Vec<PointBenchmarkResult>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parallel_multi_gpu: Option<ParallelMultiGpuResult>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub winner: Option<WinnerSummary>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WinnerSummary {
    pub name: String,
    pub score: f64,
    pub serve_command: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub emitted_config: Option<String>,
}

/// Run all configured workloads against a live OpenAI-compatible SSE endpoint.
pub async fn benchmark_endpoint(
    client: &reqwest::Client,
    base_url: &str,
    served_model: &str,
    workload: &ResolvedWorkload,
) -> Result<(
    B1Metrics,
    Vec<BatchMetrics>,
    Option<PrefixCacheMetrics>,
    Option<LongPrefillStallMetrics>,
)> {
    // 1. Short warmup request so JIT/CUDA graph capture does not skew B=1.
    let warmup_prompt = build_calibrated_prompt(
        64,
        &uuid::Uuid::new_v4().to_string(),
        "Reply with one short sentence.",
    );
    let _ = stream_chat_completion(client, base_url, served_model, &warmup_prompt, 16, 64, None)
        .await?;

    // 2. B=1 decode + TTFT (p50/p95).
    let mut b1_samples = Vec::with_capacity(workload.b1_iters);
    for i in 0..workload.b1_iters {
        let prompt = build_calibrated_prompt(
            256,
            &format!("b1-{i}-{}", uuid::Uuid::new_v4()),
            "Explain continuous batching and paged KV caches concisely.",
        );
        let sample = stream_chat_completion(
            client,
            base_url,
            served_model,
            &prompt,
            workload.max_tokens,
            256,
            None,
        )
        .await?;
        b1_samples.push(sample);
    }
    let decode_vals: Vec<f64> = b1_samples.iter().map(|s| s.decode_tps).collect();
    let ttft_vals: Vec<f64> = b1_samples.iter().map(|s| s.ttft_ms).collect();
    let itl50_vals: Vec<f64> = b1_samples.iter().filter_map(|s| s.itl_p50_ms).collect();
    let itl99_vals: Vec<f64> = b1_samples.iter().filter_map(|s| s.itl_p99_ms).collect();
    let b1 = B1Metrics {
        iters: b1_samples.len(),
        decode_tps_p50: percentile(&decode_vals, 0.50).unwrap_or(0.0),
        ttft_p50_ms: percentile(&ttft_vals, 0.50).unwrap_or(0.0),
        ttft_p95_ms: percentile(&ttft_vals, 0.95).unwrap_or(0.0),
        itl_p50_ms: percentile(&itl50_vals, 0.50),
        itl_p99_ms: percentile(&itl99_vals, 0.99),
    };

    // 3. Batched distinct-prompt concurrency sweeps (B > 1).
    let mut batch_results = Vec::new();
    for &b in &workload.batches {
        if b <= 1 {
            continue;
        }
        let metrics =
            run_concurrent_batch(client, base_url, served_model, b, 256, workload.max_tokens)
                .await?;
        batch_results.push(metrics);
    }

    // 4. Repeated long-prefix cached TTFT & cache-hit speedup.
    let prefix_cache = if workload.prefix_tokens > 0 {
        let shared_nonce = format!("prefix-{}", uuid::Uuid::new_v4());
        let p_cold = build_calibrated_prompt(
            workload.prefix_tokens,
            &shared_nonce,
            "Summarize the primary memory bottleneck in one sentence.",
        );
        let p_warm = build_calibrated_prompt(
            workload.prefix_tokens,
            &shared_nonce,
            "List two concrete ways to reduce KV cache bandwidth.",
        );
        let cold = stream_chat_completion(
            client,
            base_url,
            served_model,
            &p_cold,
            32,
            workload.prefix_tokens,
            None,
        )
        .await?;
        let warm = stream_chat_completion(
            client,
            base_url,
            served_model,
            &p_warm,
            32,
            workload.prefix_tokens,
            None,
        )
        .await?;
        Some(PrefixCacheMetrics {
            prompt_tokens: warm.prompt_tokens.max(cold.prompt_tokens),
            cold_ttft_ms: cold.ttft_ms,
            warm_ttft_ms: warm.ttft_ms,
            cache_hit_speedup: cold.ttft_ms / warm.ttft_ms.max(1e-3),
        })
    } else {
        None
    };

    // 5. Uncached long prefill + concurrent decode-during-prefill stall test.
    let long_prefill_stall = if workload.long_prompt_tokens > 0 {
        let (tx, rx) = oneshot::channel::<()>();
        let decode_prompt = build_calibrated_prompt(
            256,
            &format!("stall-decode-{}", uuid::Uuid::new_v4()),
            "Write a detailed step-by-step technical guide to GPU memory coalescing.",
        );
        let prefill_prompt = build_calibrated_prompt(
            workload.long_prompt_tokens,
            &format!("stall-prefill-{}", uuid::Uuid::new_v4()),
            "Respond with one concise sentence.",
        );

        let decode_max_tokens = workload.max_tokens.max(128);
        let c_a = client.clone();
        let url_a = base_url.to_string();
        let model_a = served_model.to_string();
        let handle_a = tokio::spawn(async move {
            stream_chat_completion(
                &c_a,
                &url_a,
                &model_a,
                &decode_prompt,
                decode_max_tokens,
                256,
                Some(tx),
            )
            .await
        });

        // Wait for Stream A to enter decode before firing the uncached long prefill B.
        let _ = rx.await;
        let sample_b = stream_chat_completion(
            client,
            base_url,
            served_model,
            &prefill_prompt,
            16,
            workload.long_prompt_tokens,
            None,
        )
        .await?;
        let sample_a = handle_a.await.context("decode stall task panicked")??;

        Some(LongPrefillStallMetrics {
            prompt_tokens: sample_b.prompt_tokens,
            prefill_ttft_ms: sample_b.ttft_ms,
            prefill_tps: sample_b.prefill_tps,
            active_decode_tps: sample_a.decode_tps,
            stall_p50_itl_ms: sample_a.itl_p50_ms,
            stall_p99_itl_ms: sample_a.itl_p99_ms,
            stall_max_itl_ms: sample_a.itl_max_ms,
        })
    } else {
        None
    };

    Ok((b1, batch_results, prefix_cache, long_prefill_stall))
}

async fn run_concurrent_batch(
    client: &reqwest::Client,
    base_url: &str,
    served_model: &str,
    batch_size: usize,
    prompt_tokens: usize,
    max_tokens: usize,
) -> Result<BatchMetrics> {
    let mut handles = Vec::with_capacity(batch_size);
    for i in 0..batch_size {
        let c = client.clone();
        let url = base_url.to_string();
        let model = served_model.to_string();
        let prompt = build_calibrated_prompt(
            prompt_tokens,
            &format!("batch-{batch_size}-{i}-{}", uuid::Uuid::new_v4()),
            "Describe three techniques for saturating tensor core throughput.",
        );
        handles.push(tokio::spawn(async move {
            stream_chat_completion(&c, &url, &model, &prompt, max_tokens, prompt_tokens, None).await
        }));
    }

    let mut samples = Vec::with_capacity(batch_size);
    for h in handles {
        if let Ok(Ok(s)) = h.await {
            samples.push(s);
        }
    }
    if samples.is_empty() {
        bail!("all {batch_size} concurrent batch streams failed");
    }

    let min_first = samples.iter().filter_map(|s| s.first_token_at).min();
    let max_last = samples.iter().filter_map(|s| s.last_token_at).max();
    let span_s = match (min_first, max_last) {
        (Some(f), Some(l)) if l > f => (l - f).as_secs_f64(),
        _ => 1e-6,
    };
    let total_decoded: usize = samples
        .iter()
        .map(|s| s.completion_tokens.saturating_sub(1).max(1))
        .sum();
    let aggregate_decode_tps = total_decoded as f64 / span_s;
    let per_stream_decode_tps =
        samples.iter().map(|s| s.decode_tps).sum::<f64>() / samples.len() as f64;
    let ttfts: Vec<f64> = samples.iter().map(|s| s.ttft_ms).collect();
    let itl99s: Vec<f64> = samples.iter().filter_map(|s| s.itl_p99_ms).collect();

    Ok(BatchMetrics {
        batch_size,
        streams_ok: samples.len(),
        aggregate_decode_tps,
        per_stream_decode_tps,
        ttft_p50_ms: percentile(&ttfts, 0.50).unwrap_or(0.0),
        ttft_p95_ms: percentile(&ttfts, 0.95).unwrap_or(0.0),
        itl_p99_ms: percentile(&itl99s, 0.99),
    })
}

async fn run_parallel_multi_gpu_probe(
    plan: &ResolvedSweepPlan,
    winner_point: &MatrixPoint,
    client: &reqwest::Client,
) -> Result<ParallelMultiGpuResult> {
    let mut servers = Vec::with_capacity(plan.gpu_targets.len());
    let mut endpoints = Vec::with_capacity(plan.gpu_targets.len());

    let spawn_res: Result<()> = async {
        for gpu in &plan.gpu_targets {
            let mut per_gpu_point = winner_point.clone();
            per_gpu_point.gpu = gpu.clone();
            per_gpu_point.name = format!("parallel-{}", gpu.short_label());
            if let Some(ref sel) = gpu.visible_selector {
                if gpu.backend == "cuda" {
                    per_gpu_point
                        .spawn_env
                        .insert("CUDA_VISIBLE_DEVICES".to_string(), sel.clone());
                } else if gpu.backend == "rocm" {
                    per_gpu_point
                        .spawn_env
                        .insert("HIP_VISIBLE_DEVICES".to_string(), sel.clone());
                    per_gpu_point
                        .spawn_env
                        .insert("ROCR_VISIBLE_DEVICES".to_string(), sel.clone());
                }
            }
            let srv = ManagedServer::spawn(
                &plan.binary,
                &per_gpu_point,
                plan.startup_timeout_secs,
                client,
            )
            .await?;
            let url = srv.base_url();
            let served = discover_served_model(client, &url, &plan.model_id).await;
            endpoints.push((gpu.clone(), url, served));
            servers.push(srv);
        }
        Ok(())
    }
    .await;

    if let Err(err) = spawn_res {
        for mut s in servers {
            s.shutdown().await;
        }
        return Err(err);
    }

    let per_gpu_batch = plan
        .workload
        .batches
        .iter()
        .copied()
        .filter(|&b| b > 1)
        .min()
        .unwrap_or(4);
    let mut handles = Vec::new();
    for (gpu_idx, (_, url, served)) in endpoints.iter().enumerate() {
        for i in 0..per_gpu_batch {
            let c = client.clone();
            let u = url.clone();
            let m = served.clone();
            let max_tok = plan.workload.max_tokens;
            let prompt = build_calibrated_prompt(
                256,
                &format!("dual-gpu-{gpu_idx}-{i}-{}", uuid::Uuid::new_v4()),
                "Explain asymmetric multi-GPU serving without tensor parallelism.",
            );
            handles.push((
                gpu_idx,
                tokio::spawn(async move {
                    stream_chat_completion(&c, &u, &m, &prompt, max_tok, 256, None).await
                }),
            ));
        }
    }

    let mut grouped: Vec<Vec<StreamSample>> = vec![Vec::new(); endpoints.len()];
    let mut all_samples = Vec::new();
    for (gpu_idx, h) in handles {
        if let Ok(Ok(sample)) = h.await {
            all_samples.push(sample.clone());
            grouped[gpu_idx].push(sample);
        }
    }

    for mut s in servers {
        s.shutdown().await;
    }

    let total_streams = endpoints.len() * per_gpu_batch;
    let combined_span = match (
        all_samples.iter().filter_map(|s| s.first_token_at).min(),
        all_samples.iter().filter_map(|s| s.last_token_at).max(),
    ) {
        (Some(f), Some(l)) if l > f => (l - f).as_secs_f64(),
        _ => 1e-6,
    };
    let combined_tokens: usize = all_samples
        .iter()
        .map(|s| s.completion_tokens.saturating_sub(1).max(1))
        .sum();
    let combined_aggregate_decode_tps = combined_tokens as f64 / combined_span;

    let mut per_gpu = Vec::with_capacity(endpoints.len());
    for ((gpu, _, _), samples) in endpoints.into_iter().zip(grouped) {
        let span = match (
            samples.iter().filter_map(|s| s.first_token_at).min(),
            samples.iter().filter_map(|s| s.last_token_at).max(),
        ) {
            (Some(f), Some(l)) if l > f => (l - f).as_secs_f64(),
            _ => 1e-6,
        };
        let toks: usize = samples
            .iter()
            .map(|s| s.completion_tokens.saturating_sub(1).max(1))
            .sum();
        let ttfts: Vec<f64> = samples.iter().map(|s| s.ttft_ms).collect();
        per_gpu.push(ParallelGpuEndpointResult {
            gpu,
            streams_ok: samples.len(),
            aggregate_decode_tps: if samples.is_empty() {
                0.0
            } else {
                toks as f64 / span
            },
            ttft_p50_ms: percentile(&ttfts, 0.50).unwrap_or(0.0),
        });
    }

    Ok(ParallelMultiGpuResult {
        total_streams,
        streams_ok: all_samples.len(),
        combined_aggregate_decode_tps,
        per_gpu,
    })
}

// ----------------------------------------------------------------------------
// Scoring, ranking, Markdown rendering & winning TOML config emission
// ----------------------------------------------------------------------------

fn peak_batch_tps(r: &PointBenchmarkResult) -> Option<f64> {
    r.batches
        .iter()
        .map(|b| b.aggregate_decode_tps)
        .reduce(f64::max)
        .or_else(|| r.b1.as_ref().map(|b| b.decode_tps_p50))
}

/// Normalize metrics across successful matrix points, compute weighted 0..100 score, and sort by rank.
pub fn score_and_rank_results(results: &mut [PointBenchmarkResult], weights: &ScoringWeights) {
    let max_b1 = results
        .iter()
        .filter(|r| r.status == "ok")
        .filter_map(|r| r.b1.as_ref().map(|b| b.decode_tps_p50))
        .reduce(f64::max)
        .unwrap_or(0.0);
    let max_batch = results
        .iter()
        .filter(|r| r.status == "ok")
        .filter_map(peak_batch_tps)
        .reduce(f64::max)
        .unwrap_or(0.0);
    let min_ttft = results
        .iter()
        .filter(|r| r.status == "ok")
        .filter_map(|r| r.b1.as_ref().map(|b| b.ttft_p50_ms))
        .filter(|&v| v > 0.0)
        .reduce(f64::min)
        .unwrap_or(0.0);
    let max_cache = results
        .iter()
        .filter(|r| r.status == "ok")
        .filter_map(|r| r.prefix_cache.as_ref().map(|p| p.cache_hit_speedup))
        .reduce(f64::max)
        .unwrap_or(0.0);
    let min_stall = results
        .iter()
        .filter(|r| r.status == "ok")
        .filter_map(|r| {
            r.long_prefill_stall
                .as_ref()
                .and_then(|s| s.stall_max_itl_ms)
        })
        .filter(|&v| v > 0.0)
        .reduce(f64::min)
        .unwrap_or(0.0);

    for r in results.iter_mut() {
        if r.status != "ok" {
            r.score = 0.0;
            continue;
        }
        let mut weighted = 0.0;
        let mut total_w = 0.0;

        if let Some(ref b1) = r.b1 {
            if max_b1 > 0.0 && weights.b1_decode > 0.0 {
                weighted += weights.b1_decode * (b1.decode_tps_p50 / max_b1).clamp(0.0, 1.0);
                total_w += weights.b1_decode;
            }
            if min_ttft > 0.0 && b1.ttft_p50_ms > 0.0 && weights.ttft > 0.0 {
                weighted += weights.ttft * (min_ttft / b1.ttft_p50_ms).clamp(0.0, 1.0);
                total_w += weights.ttft;
            }
        }
        if let Some(batch) = peak_batch_tps(r) {
            if max_batch > 0.0 && weights.batch_agg > 0.0 {
                weighted += weights.batch_agg * (batch / max_batch).clamp(0.0, 1.0);
                total_w += weights.batch_agg;
            }
        }
        if let Some(ref pc) = r.prefix_cache {
            if max_cache > 0.0 && weights.prefix_cache > 0.0 {
                weighted +=
                    weights.prefix_cache * (pc.cache_hit_speedup / max_cache).clamp(0.0, 1.0);
                total_w += weights.prefix_cache;
            }
        }
        if let Some(stall_max) = r
            .long_prefill_stall
            .as_ref()
            .and_then(|s| s.stall_max_itl_ms)
        {
            if min_stall > 0.0 && stall_max > 0.0 && weights.stall > 0.0 {
                weighted += weights.stall * (min_stall / stall_max).clamp(0.0, 1.0);
                total_w += weights.stall;
            }
        }

        r.score = if total_w > 0.0 {
            ((weighted / total_w) * 1000.0).round() / 10.0
        } else {
            0.0
        };
    }

    results.sort_by(|a, b| {
        let a_ok = a.status == "ok";
        let b_ok = b.status == "ok";
        b_ok.cmp(&a_ok)
            .then_with(|| b.score.total_cmp(&a.score))
            .then_with(|| {
                let a_b1 = a.b1.as_ref().map(|x| x.decode_tps_p50).unwrap_or(0.0);
                let b_b1 = b.b1.as_ref().map(|x| x.decode_tps_p50).unwrap_or(0.0);
                b_b1.total_cmp(&a_b1)
            })
    });

    for (idx, r) in results.iter_mut().enumerate() {
        r.rank = idx + 1;
    }
}

fn paged_cache_toml_variant(cli_name: &str) -> &'static str {
    match cli_name {
        "f8e4m3" => "F8E4M3",
        "int8" => "Int8",
        _ => "Auto",
    }
}

/// Emit a `hanzo-engine from-config` TOML file matching the winning matrix configuration.
pub fn emit_winner_toml_config(plan: &ResolvedSweepPlan, winner: &MatrixPoint) -> String {
    let mut out = String::new();
    out.push_str("# Generated by `hanzo-engine tune` live sweep\n");
    out.push_str(&format!("# Winning config: {}\n", winner.name));
    out.push_str("# Recommended environment:\n");
    for (k, v) in &winner.spawn_env {
        if k != "ENGINE_DECODE_SHARE" {
            out.push_str(&format!("#   export {k}={v}\n"));
        }
    }
    out.push_str("\ncommand = \"serve\"\n\n");
    out.push_str("[server]\n");
    out.push_str("host = \"0.0.0.0\"\n");
    out.push_str("port = 1234\n\n");
    out.push_str("[runtime]\n");
    out.push_str(&format!("max_seqs = {}\n", winner.max_seqs));
    out.push_str(&format!("prefill_chunk_size = {}\n", winner.prefill_chunk));
    match winner.dflash {
        DflashMode::Off => out.push_str("no_dflash = true\n"),
        DflashMode::On => {
            out.push_str("no_dflash = false\n");
            if let Some(ref dm) = winner.dflash_model {
                out.push_str(&format!("dflash = {:?}\n", dm));
            }
        }
    }
    out.push('\n');
    out.push_str("[paged_attn]\n");
    out.push_str("mode = \"auto\"\n");
    out.push_str(&format!(
        "cache_type = \"{}\"\n\n",
        paged_cache_toml_variant(&winner.kv_cache)
    ));
    out.push_str("[[models]]\n");
    out.push_str(&format!("kind = \"{}\"\n", plan.model_kind));
    out.push_str(&format!("model_id = {:?}\n", plan.model_id));
    out.push_str("\n[models.format]\n");
    out.push_str(&format!("num_loops = {}\n", winner.loops));
    out
}

/// Render a copy-pasteable Markdown summary report of hardware, sweep matrix, and winning config.
pub fn render_markdown_report(report: &TuneSweepReport) -> String {
    let mut md = String::new();
    md.push_str("# Hanzo Engine Tuning Sweep\n\n");
    md.push_str(&format!(
        "- **Model:** `{}`\n- **Host:** `{}/{}` ({}, {} cores, {:.1} GB RAM)\n- **Compiled Features:** `{}`\n- **Scoring Objective:** `{:?}`\n",
        report.plan.model_id,
        report.hardware.os,
        report.hardware.arch,
        report.hardware.cpu_brand,
        report.hardware.logical_cores,
        report.hardware.ram_total_bytes as f64 / 1e9,
        if report.hardware.compiled_features.is_empty() {
            "none".to_string()
        } else {
            report.hardware.compiled_features.join(", ")
        },
        report.plan.scoring.objective,
    ));

    if report.hardware.gpus.is_empty() {
        md.push_str("- **GPUs:** none detected (CPU mode)\n");
    } else {
        md.push_str(&format!(
            "- **GPUs ({}{}):**\n",
            report.hardware.gpus.len(),
            if report.hardware.heterogeneous_gpus {
                ", heterogeneous — no cross-arch TP"
            } else {
                ""
            }
        ));
        for g in &report.hardware.gpus {
            let sm = g.sm_arch.as_deref().unwrap_or("-");
            let vram = g
                .vram_total_mib
                .map(|m| {
                    format!(
                        "{:.1} GB{}",
                        m as f64 / 1024.0,
                        if g.unified_memory { " unified" } else { "" }
                    )
                })
                .unwrap_or_else(|| "unknown VRAM".to_string());
            let pci = g.pci_bus_id.as_deref().unwrap_or("-");
            md.push_str(&format!(
                "  - `{}[{}]`: {} (`{sm}`, {vram}, PCI `{pci}`)\n",
                g.backend, g.index, g.name
            ));
        }
    }
    md.push('\n');

    if report.dry_run {
        md.push_str(&format!(
            "## Dry-Run Matrix ({} configs)\n\n",
            report.plan.points.len()
        ));
        md.push_str("| # | Config | GPU | Loops | KV | Chunk | Share | DFlash | Command |\n");
        md.push_str("|---:|---|---|---:|---|---:|---:|---|---|\n");
        for (i, p) in report.plan.points.iter().enumerate() {
            md.push_str(&format!(
                "| {} | `{}` | `{}` | {} | `{}` | {} | {:.2} | `{:?}` | `{}` |\n",
                i + 1,
                p.name,
                p.gpu.short_label(),
                p.loops,
                p.kv_cache,
                p.prefill_chunk,
                p.decode_share,
                p.dflash,
                p.serve_command
            ));
        }
        if report.plan.parallel_gpus && report.plan.gpu_targets.len() > 1 {
            md.push_str(&format!(
                "\n- **Asymmetric Multi-GPU Parallel Probe:** enabled across {} GPUs (independent per-GPU instances, no TP)\n",
                report.plan.gpu_targets.len()
            ));
        }
        return md;
    }

    md.push_str("## Results\n\n");
    md.push_str("| Rank | Config | GPU | Loops | KV | Chunk | Share | DFlash | B=1 tok/s | TTFT p50 | Peak Batch tok/s | Prefix Hit | Prefill tok/s | Stall Max ITL | Score |\n");
    md.push_str("|---:|---|---|---:|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|\n");
    for r in &report.results {
        if r.status != "ok" {
            md.push_str(&format!(
                "| {} | `{}` | `{}` | {} | `{}` | {} | {:.2} | `{:?}` | ERR | - | - | - | - | - | 0.0 |\n",
                r.rank,
                r.config.name,
                r.config.gpu.short_label(),
                r.config.loops,
                r.config.kv_cache,
                r.config.prefill_chunk,
                r.config.decode_share,
                r.config.dflash,
            ));
            continue;
        }
        let b1_tps =
            r.b1.as_ref()
                .map(|b| format!("{:.1}", b.decode_tps_p50))
                .unwrap_or_else(|| "-".to_string());
        let ttft =
            r.b1.as_ref()
                .map(|b| format!("{:.0} ms", b.ttft_p50_ms))
                .unwrap_or_else(|| "-".to_string());
        let batch = r
            .batches
            .iter()
            .max_by(|a, b| a.aggregate_decode_tps.total_cmp(&b.aggregate_decode_tps))
            .map(|b| format!("{:.1} (B={})", b.aggregate_decode_tps, b.batch_size))
            .unwrap_or_else(|| "-".to_string());
        let prefix = r
            .prefix_cache
            .as_ref()
            .map(|p| format!("{:.2}x ({:.0}ms)", p.cache_hit_speedup, p.warm_ttft_ms))
            .unwrap_or_else(|| "-".to_string());
        let prefill = r
            .long_prefill_stall
            .as_ref()
            .map(|s| format!("{:.0}", s.prefill_tps))
            .unwrap_or_else(|| "-".to_string());
        let stall = r
            .long_prefill_stall
            .as_ref()
            .and_then(|s| s.stall_max_itl_ms)
            .map(|m| format!("{m:.1} ms"))
            .unwrap_or_else(|| "-".to_string());
        md.push_str(&format!(
            "| {} | `{}` | `{}` | {} | `{}` | {} | {:.2} | `{:?}` | {} | {} | {} | {} | {} | {} | **{:.1}** |\n",
            r.rank,
            r.config.name,
            r.config.gpu.short_label(),
            r.config.loops,
            r.config.kv_cache,
            r.config.prefill_chunk,
            r.config.decode_share,
            r.config.dflash,
            b1_tps,
            ttft,
            batch,
            prefix,
            prefill,
            stall,
            r.score,
        ));
    }

    if let Some(ref parallel) = report.parallel_multi_gpu {
        md.push_str("\n## Asymmetric Multi-GPU Parallel Throughput (No TP)\n\n");
        md.push_str(&format!(
            "- **Combined Host Aggregate:** `{:.1} tok/s` ({}/{} streams ok)\n\n",
            parallel.combined_aggregate_decode_tps, parallel.streams_ok, parallel.total_streams
        ));
        md.push_str("| GPU | Name | Streams OK | Aggregate tok/s | TTFT p50 |\n");
        md.push_str("|---|---|---:|---:|---:|\n");
        for ep in &parallel.per_gpu {
            md.push_str(&format!(
                "| `{}` | {} | {} | {:.1} | {:.0} ms |\n",
                ep.gpu.short_label(),
                ep.gpu.name,
                ep.streams_ok,
                ep.aggregate_decode_tps,
                ep.ttft_p50_ms
            ));
        }
    }

    if let Some(ref win) = report.winner {
        md.push_str("\n## Winning Serve Command\n\n```bash\n");
        md.push_str(&win.serve_command);
        md.push_str("\n```\n");
        if let Some(ref cfg) = win.emitted_config {
            md.push_str(&format!(
                "\nOr run from emitted TOML:\n\n```bash\nhanzo-engine from-config --file {cfg}\n```\n"
            ));
        }
    }

    md
}

// ----------------------------------------------------------------------------
// Top-level live sweep entrypoint
// ----------------------------------------------------------------------------

pub async fn run_tune_sweep(
    model_type: Option<ModelType>,
    _global: GlobalOptions,
    profile: TuneProfileArg,
    json_stdout: bool,
    emit_config: Option<PathBuf>,
    args: TuneSweepArgs,
) -> Result<()> {
    let spec = match &args.spec {
        Some(path) => {
            let text = std::fs::read_to_string(path)
                .with_context(|| format!("failed to read --spec {}", path.display()))?;
            let parsed: TuneSpecFile = toml::from_str(&text)
                .with_context(|| format!("failed to parse TOML in {}", path.display()))?;
            Some(parsed)
        }
        None => None,
    };

    let inventory = collect_hardware_inventory();
    let plan = resolve_sweep_plan(
        model_type.as_ref(),
        profile,
        &args,
        spec.as_ref(),
        &inventory,
    )?;

    if args.dry_run {
        let report = TuneSweepReport {
            timestamp_utc: chrono::Utc::now().to_rfc3339(),
            dry_run: true,
            hardware: inventory,
            plan,
            results: Vec::new(),
            parallel_multi_gpu: None,
            winner: None,
        };
        if let Some(ref path) = args.out_json {
            std::fs::write(path, serde_json::to_string_pretty(&report)?)?;
        }
        if json_stdout {
            println!("{}", serde_json::to_string_pretty(&report)?);
        } else {
            print!("{}", render_markdown_report(&report));
        }
        return Ok(());
    }

    let client = reqwest::Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(1800))
        .build()?;

    let mut results = Vec::with_capacity(plan.points.len());
    for (idx, point) in plan.points.iter().enumerate() {
        eprintln!(
            "[tune] ({}/{}) launching `{}` on {}...",
            idx + 1,
            plan.points.len(),
            point.name,
            point.gpu.short_label()
        );
        let outcome: Result<PointBenchmarkResult> = async {
            let mut server =
                ManagedServer::spawn(&plan.binary, point, plan.startup_timeout_secs, &client)
                    .await?;
            let base_url = server.base_url();
            let served_model = discover_served_model(&client, &base_url, &plan.model_id).await;

            let bench_res = tokio::select! {
                res = benchmark_endpoint(&client, &base_url, &served_model, &plan.workload) => res,
                _ = tokio::signal::ctrl_c() => {
                    server.shutdown().await;
                    bail!("interrupted by Ctrl-C");
                }
            };
            server.shutdown().await;

            let (b1, batches, prefix_cache, long_prefill_stall) = bench_res?;
            Ok(PointBenchmarkResult {
                config: point.clone(),
                served_model,
                status: "ok".to_string(),
                error: None,
                b1: Some(b1),
                batches,
                prefix_cache,
                long_prefill_stall,
                score: 0.0,
                rank: 0,
            })
        }
        .await;

        match outcome {
            Ok(res) => results.push(res),
            Err(err) => {
                eprintln!("[tune] config `{}` failed: {err:#}", point.name);
                results.push(PointBenchmarkResult {
                    config: point.clone(),
                    served_model: plan.model_id.clone(),
                    status: "error".to_string(),
                    error: Some(format!("{err:#}")),
                    b1: None,
                    batches: Vec::new(),
                    prefix_cache: None,
                    long_prefill_stall: None,
                    score: 0.0,
                    rank: 0,
                });
            }
        }
    }

    score_and_rank_results(&mut results, &plan.scoring);

    let winner_point = results
        .iter()
        .find(|r| r.status == "ok")
        .map(|r| (r.config.clone(), r.score));

    let parallel_multi_gpu = if plan.parallel_gpus && plan.gpu_targets.len() > 1 {
        if let Some((ref win_cfg, _)) = winner_point {
            eprintln!(
                "[tune] running asymmetric multi-GPU parallel throughput test across {} GPUs...",
                plan.gpu_targets.len()
            );
            match run_parallel_multi_gpu_probe(&plan, win_cfg, &client).await {
                Ok(res) => Some(res),
                Err(err) => {
                    eprintln!("[tune] parallel multi-GPU probe failed: {err:#}");
                    None
                }
            }
        } else {
            None
        }
    } else {
        None
    };

    let emitted_path =
        if let (Some(ref path), Some((ref win_cfg, _))) = (&emit_config, &winner_point) {
            let toml_text = emit_winner_toml_config(&plan, win_cfg);
            std::fs::write(path, toml_text)
                .with_context(|| format!("failed to write --emit-config {}", path.display()))?;
            Some(path.display().to_string())
        } else {
            None
        };

    let winner = winner_point.map(|(cfg, score)| WinnerSummary {
        name: cfg.name,
        score,
        serve_command: cfg.serve_command,
        emitted_config: emitted_path,
    });

    let report = TuneSweepReport {
        timestamp_utc: chrono::Utc::now().to_rfc3339(),
        dry_run: false,
        hardware: inventory,
        plan,
        results,
        parallel_multi_gpu,
        winner,
    };

    if let Some(ref path) = args.out_json {
        std::fs::write(path, serde_json::to_string_pretty(&report)?)
            .with_context(|| format!("failed to write --out-json {}", path.display()))?;
    }

    if json_stdout {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        print!("{}", render_markdown_report(&report));
    }

    Ok(())
}

// ============================================================================
// Unit & integration tests (matrix, TOML DSL, SSE/ITL math, ranking, mock HTTP)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{
        body::Body,
        extract::State,
        http::StatusCode,
        response::{IntoResponse, Response},
        routing::{get, post},
        Json, Router,
    };
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    fn sample_heterogeneous_inventory() -> HardwareInventory {
        let csv = "\
0, GPU-aaaa-1111, NVIDIA Thor Integrated GPU, 11.0, [N/A], [N/A], 00000000:00:00.0, 575.51.03
1, GPU-bbbb-2222, NVIDIA RTX PRO 6000 Blackwell, 12.0, 97887, 96000, 00000000:01:00.0, 575.51.03
";
        let gpus = parse_nvidia_smi_csv(csv, Some(128 * 1024 * 1024 * 1024));
        let hetero = is_heterogeneous(&gpus);
        HardwareInventory {
            os: "linux".to_string(),
            arch: "aarch64".to_string(),
            cpu_brand: "ARM Neoverse-V3AE".to_string(),
            logical_cores: 14,
            ram_total_bytes: 128 * 1024 * 1024 * 1024,
            compiled_features: vec!["cuda".to_string(), "flash-attn".to_string()],
            gpus,
            heterogeneous_gpus: hetero,
        }
    }

    #[test]
    fn nvidia_smi_heterogeneous_gpu_parsing_and_selection() {
        let inv = sample_heterogeneous_inventory();
        assert!(inv.heterogeneous_gpus);
        assert_eq!(inv.gpus.len(), 2);
        assert_eq!(inv.gpus[0].sm_arch.as_deref(), Some("sm_110"));
        assert!(inv.gpus[0].unified_memory);
        assert_eq!(inv.gpus[0].vram_total_mib, Some(128 * 1024));
        assert_eq!(inv.gpus[1].sm_arch.as_deref(), Some("sm_120"));
        assert!(!inv.gpus[1].unified_memory);
        assert_eq!(inv.gpus[1].vram_total_mib, Some(97887));

        // `primary` picks discrete RTX PRO 6000 Blackwell over unified Thor.
        let primary = resolve_gpu_targets(&inv, "primary").unwrap();
        assert_eq!(primary.len(), 1);
        assert_eq!(primary[0].index, 1);
        assert_eq!(primary[0].sm_arch.as_deref(), Some("sm_120"));

        // `all` returns both GPUs independently.
        let all = resolve_gpu_targets(&inv, "all").unwrap();
        assert_eq!(all.len(), 2);

        // UUID prefix lookup works.
        let by_uuid = resolve_gpu_targets(&inv, "GPU-aaaa").unwrap();
        assert_eq!(by_uuid.len(), 1);
        assert_eq!(by_uuid[0].index, 0);
    }

    #[test]
    fn matrix_expansion_deduplication_and_pci_bus_id() {
        let inv = sample_heterogeneous_inventory();
        let args = TuneSweepArgs {
            loops: Some(vec![1, 3, 1]),
            kv_cache: Some(vec!["f8e4m3".to_string(), "auto".to_string()]),
            prefill_chunks: Some(vec![2048, 4096]),
            decode_shares: Some(vec![0.5, 0.7]),
            dflash: Some(vec![DflashMode::Off, DflashMode::On]),
            dflash_model: Some("/data/models/zen7-dflash2".to_string()),
            batches: Some(vec![1, 8, 16, 24]),
            gpus: Some("primary".to_string()),
            dry_run: true,
            ..Default::default()
        };
        let spec = TuneSpecFile {
            model: Some("/data/models/zen7-35b".to_string()),
            ..Default::default()
        };

        let plan =
            resolve_sweep_plan(None, TuneProfileArg::Balanced, &args, Some(&spec), &inv).unwrap();
        // 1 gpu * 2 unique loops * 2 kv * 2 chunks * 2 shares * 2 dflash = 32 unique points.
        assert_eq!(plan.points.len(), 32);
        for p in &plan.points {
            assert_eq!(
                p.spawn_env.get("CUDA_DEVICE_ORDER").map(String::as_str),
                Some("PCI_BUS_ID")
            );
            assert_eq!(
                p.spawn_env.get("CUDA_VISIBLE_DEVICES").map(String::as_str),
                Some("1")
            );
            assert!(p.serve_command.contains("CUDA_DEVICE_ORDER=PCI_BUS_ID"));
            assert!(p.serve_command.contains("HANZO_DECODE_SHARE="));
            match p.dflash {
                DflashMode::Off => assert!(p.spawn_args.contains(&"--no-dflash".to_string())),
                DflashMode::On => {
                    assert!(p.spawn_args.contains(&"--dflash".to_string()));
                    assert!(p
                        .spawn_args
                        .contains(&"/data/models/zen7-dflash2".to_string()));
                }
            }
        }
    }

    #[test]
    fn toml_spec_dsl_and_cli_precedence() {
        let toml_text = r#"
model = "/data/models/zen7-35b"
preset = "coding-agent"
gpus = "all"
dflash_model = "/data/models/zen7-dflash2"

[matrix]
loops = [1, 3]
kv_cache = ["f8e4m3"]
prefill_chunks = [4096]
decode_shares = [0.5]
dflash = ["off"]

[workload]
batches = [1, 4, 8]
prefix_tokens = 107000
long_prompt_tokens = 170000
max_tokens = 256

[scoring]
objective = "coding-agent"
b1_decode_weight = 0.40
"#;
        let spec: TuneSpecFile = toml::from_str(toml_text).unwrap();
        let inv = sample_heterogeneous_inventory();
        // CLI overrides `loops` and `max_tokens` while keeping TOML `prefix_tokens`/`gpus`.
        let cli = TuneSweepArgs {
            loops: Some(vec![1]),
            max_tokens: Some(128),
            dry_run: true,
            ..Default::default()
        };
        let plan =
            resolve_sweep_plan(None, TuneProfileArg::Balanced, &cli, Some(&spec), &inv).unwrap();
        assert_eq!(plan.gpu_targets.len(), 2);
        assert!(plan.parallel_gpus);
        assert_eq!(plan.points.len(), 2); // 2 GPUs * 1 loop * 1 kv * 1 chunk * 1 share * 1 dflash
        assert_eq!(plan.workload.prefix_tokens, 107000);
        assert_eq!(plan.workload.long_prompt_tokens, 170000);
        assert_eq!(plan.workload.max_tokens, 128);
        assert!((plan.scoring.b1_decode - 0.40).abs() < 1e-9);
    }

    #[test]
    fn sse_parser_and_itl_percentile_math() {
        assert!(parse_sse_line("").unwrap().is_none());
        assert!(parse_sse_line(": keepalive").unwrap().is_none());

        let tok = parse_sse_line(r#"data: {"choices":[{"delta":{"content":"hello"}}]}"#)
            .unwrap()
            .unwrap();
        assert!(tok.has_token);
        assert!(!tok.done);

        let reason =
            parse_sse_line(r#"data:{"choices":[{"delta":{"reasoning_content":"step 1"}}]}"#)
                .unwrap()
                .unwrap();
        assert!(reason.has_token);

        let usage = parse_sse_line(
            r#"data: {"choices":[],"usage":{"prompt_tokens":512,"completion_tokens":16}}"#,
        )
        .unwrap()
        .unwrap();
        assert!(!usage.has_token);
        assert_eq!(usage.prompt_tokens, Some(512));
        assert_eq!(usage.completion_tokens, Some(16));

        let done = parse_sse_line("data: [DONE]").unwrap().unwrap();
        assert!(done.done);

        // Timing math: 5 chunks spaced 10ms, 10ms, 10ms, 100ms (spike).
        let t0 = Instant::now();
        let times = vec![
            t0 + Duration::from_millis(50),
            t0 + Duration::from_millis(60),
            t0 + Duration::from_millis(70),
            t0 + Duration::from_millis(80),
            t0 + Duration::from_millis(180),
        ];
        let summary = summarize_stream_timings(t0, &times, 1000, 5).unwrap();
        assert!((summary.ttft_ms - 50.0).abs() < 1.0);
        assert!((summary.itl_p50_ms.unwrap() - 10.0).abs() < 1.0);
        assert!((summary.itl_max_ms.unwrap() - 100.0).abs() < 1.0);
        // 4 intervals over 130ms => ~30.77 tok/s.
        assert!((summary.decode_tps - (4.0 / 0.130)).abs() < 0.5);
    }

    #[test]
    fn scoring_and_ranking_orders_winner_first() {
        let inv = sample_heterogeneous_inventory();
        let args = TuneSweepArgs {
            prefill_chunks: Some(vec![2048, 8192]),
            gpus: Some("primary".to_string()),
            ..Default::default()
        };
        let spec = TuneSpecFile {
            model: Some("test-model".to_string()),
            ..Default::default()
        };
        let plan =
            resolve_sweep_plan(None, TuneProfileArg::Balanced, &args, Some(&spec), &inv).unwrap();

        let mut results = vec![
            PointBenchmarkResult {
                config: plan.points[0].clone(),
                served_model: "test-model".to_string(),
                status: "ok".to_string(),
                error: None,
                b1: Some(B1Metrics {
                    iters: 3,
                    decode_tps_p50: 120.0,
                    ttft_p50_ms: 40.0,
                    ttft_p95_ms: 45.0,
                    itl_p50_ms: Some(8.0),
                    itl_p99_ms: Some(12.0),
                }),
                batches: vec![BatchMetrics {
                    batch_size: 8,
                    streams_ok: 8,
                    aggregate_decode_tps: 640.0,
                    per_stream_decode_tps: 80.0,
                    ttft_p50_ms: 60.0,
                    ttft_p95_ms: 75.0,
                    itl_p99_ms: Some(16.0),
                }],
                prefix_cache: Some(PrefixCacheMetrics {
                    prompt_tokens: 32768,
                    cold_ttft_ms: 1200.0,
                    warm_ttft_ms: 100.0,
                    cache_hit_speedup: 12.0,
                }),
                long_prefill_stall: Some(LongPrefillStallMetrics {
                    prompt_tokens: 32768,
                    prefill_ttft_ms: 1500.0,
                    prefill_tps: 21845.0,
                    active_decode_tps: 95.0,
                    stall_p50_itl_ms: Some(10.0),
                    stall_p99_itl_ms: Some(25.0),
                    stall_max_itl_ms: Some(30.0),
                }),
                score: 0.0,
                rank: 0,
            },
            PointBenchmarkResult {
                config: plan.points[1].clone(),
                served_model: "test-model".to_string(),
                status: "ok".to_string(),
                error: None,
                b1: Some(B1Metrics {
                    iters: 3,
                    decode_tps_p50: 110.0,
                    ttft_p50_ms: 60.0,
                    ttft_p95_ms: 70.0,
                    itl_p50_ms: Some(9.0),
                    itl_p99_ms: Some(20.0),
                }),
                batches: vec![BatchMetrics {
                    batch_size: 8,
                    streams_ok: 8,
                    aggregate_decode_tps: 680.0,
                    per_stream_decode_tps: 85.0,
                    ttft_p50_ms: 90.0,
                    ttft_p95_ms: 120.0,
                    itl_p99_ms: Some(30.0),
                }],
                prefix_cache: Some(PrefixCacheMetrics {
                    prompt_tokens: 32768,
                    cold_ttft_ms: 1200.0,
                    warm_ttft_ms: 150.0,
                    cache_hit_speedup: 8.0,
                }),
                long_prefill_stall: Some(LongPrefillStallMetrics {
                    prompt_tokens: 32768,
                    prefill_ttft_ms: 1400.0,
                    prefill_tps: 23405.0,
                    active_decode_tps: 60.0,
                    stall_p50_itl_ms: Some(14.0),
                    stall_p99_itl_ms: Some(140.0),
                    stall_max_itl_ms: Some(180.0),
                }),
                score: 0.0,
                rank: 0,
            },
        ];

        score_and_rank_results(
            &mut results,
            &ScoringWeights::from_objective(ScoringObjective::CodingAgent),
        );
        assert_eq!(results[0].rank, 1);
        assert_eq!(results[0].config.prefill_chunk, 2048);
        assert!(results[0].score > results[1].score);
    }

    #[test]
    fn emit_winner_toml_roundtrips_through_load_cli_config() {
        let inv = sample_heterogeneous_inventory();
        let args = TuneSweepArgs {
            loops: Some(vec![3]),
            kv_cache: Some(vec!["f8e4m3".to_string()]),
            prefill_chunks: Some(vec![4096]),
            dflash: Some(vec![DflashMode::On]),
            dflash_model: Some("/data/models/zen7-dflash2".to_string()),
            ..Default::default()
        };
        let spec = TuneSpecFile {
            model: Some("/data/models/zen7-35b".to_string()),
            ..Default::default()
        };
        let plan =
            resolve_sweep_plan(None, TuneProfileArg::Balanced, &args, Some(&spec), &inv).unwrap();
        let toml_text = emit_winner_toml_config(&plan, &plan.points[0]);

        let tmp = tempfile::Builder::new().suffix(".toml").tempfile().unwrap();
        std::fs::write(tmp.path(), &toml_text).unwrap();
        let loaded = crate::config::load_cli_config(tmp.path())
            .expect("emitted TOML must deserialize cleanly via load_cli_config");
        match loaded {
            crate::config::CliConfig::Serve(cfg) => {
                assert_eq!(cfg.runtime.prefill_chunk_size, Some(4096));
                assert_eq!(
                    cfg.runtime.dflash.as_deref(),
                    Some("/data/models/zen7-dflash2")
                );
                assert!(!cfg.runtime.no_dflash);
                assert_eq!(
                    cfg.paged_attn.cache_type,
                    hanzo_engine::PagedCacheType::F8E4M3
                );
                assert_eq!(cfg.models.len(), 1);
                assert_eq!(cfg.models[0].model_id, "/data/models/zen7-35b");
                assert_eq!(cfg.models[0].format.num_loops, 3);
            }
            _ => panic!("expected CliConfig::Serve"),
        }
    }

    #[derive(Clone)]
    struct MockSseState {
        seen_prefix: Arc<AtomicBool>,
        requests: Arc<AtomicUsize>,
    }

    async fn mock_models() -> Json<Value> {
        Json(json!({ "data": [{ "id": "mock-zen7-blackwell" }] }))
    }

    async fn mock_chat_completions(
        State(state): State<MockSseState>,
        Json(req): Json<Value>,
    ) -> Response {
        state.requests.fetch_add(1, Ordering::Relaxed);
        let max_tokens = req
            .get("max_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(8)
            .min(12) as usize;
        let prompt = req["messages"][0]["content"]
            .as_str()
            .unwrap_or_default()
            .to_string();
        let prompt_tokens = (prompt.split_whitespace().count() * 4 / 3).max(16);

        let is_prefix = prompt.contains("Session prefix-");
        let ttft_ms = if is_prefix {
            if state.seen_prefix.swap(true, Ordering::SeqCst) {
                5 // warm prefix cache hit
            } else {
                45 // cold prefix prefill
            }
        } else if prompt.contains("Session stall-prefill-") {
            35
        } else {
            8
        };

        let stream = async_stream_sse(ttft_ms, max_tokens, prompt_tokens);
        Response::builder()
            .status(StatusCode::OK)
            .header("content-type", "text/event-stream")
            .body(Body::from_stream(stream))
            .unwrap()
            .into_response()
    }

    fn async_stream_sse(
        ttft_ms: u64,
        n_tokens: usize,
        prompt_tokens: usize,
    ) -> impl futures_util::Stream<Item = std::result::Result<String, std::io::Error>> {
        let (tx, rx) = tokio::sync::mpsc::channel(32);
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(ttft_ms)).await;
            for i in 0..n_tokens {
                let line = format!(
                    "data: {}\n\n",
                    json!({ "choices": [{ "delta": { "content": format!("t{i} ") } }] })
                );
                if tx.send(Ok(line)).await.is_err() {
                    return;
                }
                tokio::time::sleep(Duration::from_millis(4)).await;
            }
            let usage_line = format!(
                "data: {}\n\ndata: [DONE]\n\n",
                json!({
                    "choices": [],
                    "usage": { "prompt_tokens": prompt_tokens, "completion_tokens": n_tokens }
                })
            );
            let _ = tx.send(Ok(usage_line)).await;
        });

        futures_util::stream::unfold(rx, |mut rx| async move {
            rx.recv().await.map(|item| (item, rx))
        })
    }

    #[tokio::test]
    async fn mock_http_sse_server_end_to_end_workloads_and_reports() {
        let state = MockSseState {
            seen_prefix: Arc::new(AtomicBool::new(false)),
            requests: Arc::new(AtomicUsize::new(0)),
        };
        let app = Router::new()
            .route("/health", get(|| async { StatusCode::OK }))
            .route("/v1/models", get(mock_models))
            .route("/v1/chat/completions", post(mock_chat_completions))
            .with_state(state.clone());

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server_task = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let base_url = format!("http://{addr}");
        let served = discover_served_model(&client, &base_url, "fallback").await;
        assert_eq!(served, "mock-zen7-blackwell");

        let workload = ResolvedWorkload {
            batches: vec![1, 4],
            prefix_tokens: 512,
            long_prompt_tokens: 512,
            max_tokens: 10,
            b1_iters: 2,
        };
        let (b1, batches, prefix, stall) =
            benchmark_endpoint(&client, &base_url, &served, &workload)
                .await
                .unwrap();

        assert_eq!(b1.iters, 2);
        assert!(b1.decode_tps_p50 > 0.0);
        assert!(b1.ttft_p50_ms > 0.0);
        assert_eq!(batches.len(), 1);
        assert_eq!(batches[0].batch_size, 4);
        assert_eq!(batches[0].streams_ok, 4);
        assert!(batches[0].aggregate_decode_tps > b1.decode_tps_p50);

        let prefix = prefix.unwrap();
        assert!(
            prefix.cache_hit_speedup > 2.0,
            "expected warm cache speedup > 2x, got {:.2}x (cold={:.1}ms, warm={:.1}ms)",
            prefix.cache_hit_speedup,
            prefix.cold_ttft_ms,
            prefix.warm_ttft_ms
        );

        let stall = stall.unwrap();
        assert!(stall.prefill_tps > 0.0);
        assert!(stall.stall_max_itl_ms.is_some());

        // Render Markdown + JSON report end-to-end.
        let inv = sample_heterogeneous_inventory();
        let spec = TuneSpecFile {
            model: Some("mock-zen7-blackwell".to_string()),
            ..Default::default()
        };
        let plan = resolve_sweep_plan(
            None,
            TuneProfileArg::Balanced,
            &TuneSweepArgs::default(),
            Some(&spec),
            &inv,
        )
        .unwrap();
        let mut results = vec![PointBenchmarkResult {
            config: plan.points[0].clone(),
            served_model: served,
            status: "ok".to_string(),
            error: None,
            b1: Some(b1),
            batches,
            prefix_cache: Some(prefix),
            long_prefill_stall: Some(stall),
            score: 0.0,
            rank: 0,
        }];
        score_and_rank_results(&mut results, &plan.scoring);

        let report = TuneSweepReport {
            timestamp_utc: "2026-12-18T00:00:00Z".to_string(),
            dry_run: false,
            hardware: inv,
            plan,
            winner: Some(WinnerSummary {
                name: results[0].config.name.clone(),
                score: results[0].score,
                serve_command: results[0].config.serve_command.clone(),
                emitted_config: None,
            }),
            results,
            parallel_multi_gpu: None,
        };
        let md = render_markdown_report(&report);
        assert!(md.contains("# Hanzo Engine Tuning Sweep"));
        assert!(md.contains("NVIDIA RTX PRO 6000 Blackwell"));
        assert!(md.contains("Winning Serve Command"));
        assert!(md.contains("CUDA_DEVICE_ORDER=PCI_BUS_ID"));

        let json_str = serde_json::to_string_pretty(&report).unwrap();
        let parsed: Value = serde_json::from_str(&json_str).unwrap();
        assert_eq!(parsed["results"][0]["rank"], 1);
        assert!(parsed["results"][0]["score"].as_f64().unwrap() > 0.0);

        server_task.abort();
    }

    #[test]
    fn cli_tune_args_parse_both_static_and_sweep_modes() {
        use crate::args::{Cli, Command};
        use clap::Parser;

        // Classic static auto-tune mode stays intact when no sweep flags are given.
        let parsed_static = Cli::try_parse_from(["hanzo-engine", "tune", "-m", "Qwen/Qwen3-4B"])
            .expect("static tune must parse");
        match parsed_static.command {
            Command::Tune { sweep, .. } => assert!(!sweep.is_sweep_mode()),
            _ => panic!("expected Command::Tune"),
        }

        // Declarative live sweep mode activates on preset/matrix/dry-run flags.
        let parsed_sweep = Cli::try_parse_from([
            "hanzo-engine",
            "tune",
            "-m",
            "/data/models/zen7-35b",
            "--preset",
            "coding-agent",
            "--loops",
            "1,3",
            "--kv-cache",
            "f8e4m3,auto",
            "--prefill-chunks",
            "2048,4096,8192",
            "--decode-shares",
            "0.5,0.7",
            "--dflash",
            "off,on",
            "--batches",
            "1,4,8,16,24",
            "--gpus",
            "all",
            "--dry-run",
        ])
        .expect("sweep tune must parse");
        match parsed_sweep.command {
            Command::Tune { sweep, .. } => {
                assert!(sweep.is_sweep_mode());
                assert_eq!(sweep.preset, Some(TunePreset::CodingAgent));
                assert_eq!(sweep.loops, Some(vec![1, 3]));
                assert_eq!(
                    sweep.kv_cache,
                    Some(vec!["f8e4m3".to_string(), "auto".to_string()])
                );
                assert_eq!(sweep.prefill_chunks, Some(vec![2048, 4096, 8192]));
                assert_eq!(sweep.decode_shares, Some(vec![0.5, 0.7]));
                assert_eq!(sweep.dflash, Some(vec![DflashMode::Off, DflashMode::On]));
                assert_eq!(sweep.batches, Some(vec![1, 4, 8, 16, 24]));
                assert_eq!(sweep.gpus.as_deref(), Some("all"));
                assert!(sweep.dry_run);
            }
            _ => panic!("expected Command::Tune"),
        }
    }
}
