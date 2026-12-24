use anyhow::Result;
use clap::Parser;
use hanzo_engine::{
    initialize_logging, McpClientConfig, ModelSelected, PagedCacheType, SearchEmbeddingModel,
    TokenSource,
};
use rust_mcp_sdk::schema::LATEST_PROTOCOL_VERSION;
use std::collections::HashMap;
use std::path::PathBuf;
use tokio::join;
use tracing::{error, info, warn};

use hanzo_server_core::{
    decisions::{KaiConfig, KaiRuntime},
    defaults::Defaults,
    router::RouterBuilder,
    server::{
        configure_paged_attn_from_flags, defaults, get_search_embedding_model, ModelConfig,
        ServerBuilder,
    },
};

mod interactive_mode;
use interactive_mode::interactive_mode;
mod mcp_server;

#[derive(Parser)]
#[command(version, about, long_about = None)]
struct Args {
    /// IP to serve on. Defaults to "0.0.0.0"
    #[arg(long)]
    serve_ip: Option<String>,

    /// Integer seed to ensure reproducible random number generation.
    #[arg(short, long)]
    seed: Option<u64>,

    /// Port to serve on.
    #[arg(short, long)]
    port: Option<u16>,

    /// Log all responses and requests to this file
    #[clap(long, short)]
    log: Option<String>,

    /// Model selector
    #[clap(subcommand)]
    model: ModelSelected,

    /// Maximum running sequences at any time. If the `tgt_non_granular_index` flag is set for X-LoRA models, this will be set to 1.
    #[arg(long, default_value_t = defaults::MAX_SEQS)]
    max_seqs: usize,

    /// Use no KV cache.
    #[arg(long, default_value_t = defaults::NO_KV_CACHE)]
    no_kv_cache: bool,

    /// Chat template file with a JINJA file with `messages`, `add_generation_prompt`, `bos_token`, `eos_token`, and `unk_token` as inputs.
    /// Used if the automatic deserialization fails. If this ends with `.json` (ie., it is a file) then that template is loaded.
    #[arg(short, long)]
    chat_template: Option<String>,

    /// Explicit JINJA chat template file (.jinja) to be used. If specified, this overrides all other chat templates.
    #[arg(short, long)]
    jinja_explicit: Option<String>,

    /// Source of the token for authentication.
    /// Can be in the formats: `literal:<value>`, `env:<value>`, `path:<value>`, `cache` to use a cached token, or `none` to use no token.
    /// Defaults to `cache`.
    #[arg(long, default_value_t = defaults::TOKEN_SOURCE, value_parser = parse_token_source)]
    token_source: TokenSource,

    /// Enter interactive mode instead of serving a chat server.
    #[clap(long, short, action)]
    interactive_mode: bool,

    /// Number of prefix caches to hold on the device. Other caches are evicted to the CPU based on a LRU strategy.
    #[arg(long, default_value_t = defaults::PREFIX_CACHE_N)]
    prefix_cache_n: usize,

    /// NOTE: This can be omitted to use automatic device mapping!
    /// Number of device layers to load and run on GPU(s). All others will be on the CPU.
    /// If one GPU is used, then this value should be an integer. Otherwise, it follows the following pattern:
    /// ORD:NUM;... Where ORD is a unique device ordinal and NUM is the number of layers for that device.
    #[arg(short, long, value_parser, value_delimiter = ';')]
    num_device_layers: Option<Vec<String>>,

    /// In-situ quantization to apply.
    #[arg(long = "isq")]
    in_situ_quant: Option<String>,

    /// GPU memory to allocate for KV cache with PagedAttention in MBs.
    /// PagedAttention is supported on CUDA and Metal. It is automatically activated on CUDA but not on Metal.
    /// The priority is as follows: `pa-ctxt-len` > `pa-gpu-mem-usage` > `pa-gpu-mem`.
    #[arg(long = "pa-gpu-mem")]
    paged_attn_gpu_mem: Option<usize>,

    /// Percentage of GPU memory to utilize after allocation of KV cache with PagedAttention, from 0 to 1.
    /// If this is not set and the device is CUDA, it will default to `0.9`.
    /// PagedAttention is supported on CUDA and Metal. It is automatically activated on CUDA but not on Metal.
    /// The priority is as follows: `pa-ctxt-len` > `pa-gpu-mem-usage` > `pa-gpu-mem`.
    #[arg(long = "pa-gpu-mem-usage")]
    paged_attn_gpu_mem_usage: Option<f32>,

    /// Total context length to allocate the KV cache for (total number of tokens which the KV cache can hold).
    /// PagedAttention is supported on CUDA and Metal. It is automatically activated on CUDA but not on Metal.
    /// The priority is as follows: `pa-ctxt-len` > `pa-gpu-mem-usage` > `pa-gpu-mem`.
    /// This is the default setting, and it defaults to the `max-seq-len` specified in after the model type.
    #[arg(long = "pa-ctxt-len")]
    paged_ctxt_len: Option<usize>,

    /// PagedAttention KV cache type (`auto`, `fp8`/`f8e4m3`, `int8`, `q4`/`int4`, `q3`/`turboquant`/`polar`).
    /// Defaults to `auto`.
    #[arg(
        long = "pa-cache-type",
        visible_alias = "kv-cache-dtype",
        value_parser = parse_cache_type
    )]
    cache_type: Option<PagedCacheType>,

    /// Block size (number of tokens per block) for PagedAttention. If this is not set and the device is CUDA, it will default to 32.
    /// PagedAttention is supported on CUDA and Metal. It is automatically activated on CUDA but not on Metal.
    #[arg(long = "pa-blk-size")]
    paged_attn_block_size: Option<usize>,

    /// Disable PagedAttention on CUDA. Because PagedAttention is already disabled on Metal, this is only applicable on CUDA.
    #[arg(
        long = "no-paged-attn",
        default_value_t = false,
        conflicts_with = "paged_attn"
    )]
    no_paged_attn: bool,

    /// Enable PagedAttention on Metal. Because PagedAttention is already enabled on CUDA, this is only applicable on Metal.
    #[arg(
        long = "paged-attn",
        default_value_t = false,
        conflicts_with_all = ["no_paged_attn", "cpu"]
    )]
    paged_attn: bool,

    /// Use CPU only
    #[arg(long)]
    cpu: bool,

    /// Device / memory preset (`auto|nano|mobile|mini|pro|console|handheld|desktop`).
    #[arg(long = "low-mem", default_value = "auto", value_parser = parse_low_mem)]
    low_mem: hanzo_ml::quantized::expert_stream::LowMemoryProfile,

    /// Explicit expert-cache RAM budget for extreme low-memory MoE streaming (e.g. `256M`, `512M`, `2G`).
    #[arg(long = "mem-budget", value_parser = parse_mem_budget)]
    mem_budget: Option<u64>,

    /// Stream routed MoE expert banks from disk through a bounded LRU cache (auto-enabled by `--mem-budget`).
    #[arg(long = "stream-experts", default_value_t = false)]
    stream_experts: bool,

    /// Bypass OS file page cache (`F_NOCACHE` / `MADV_DONTNEED`) for deterministic low-RAM runs & benchmarks.
    #[arg(long = "no-page-cache", default_value_t = false)]
    no_page_cache: bool,

    /// Dynamically shrink/grow SSD expert LRU cache under live OS RAM pressure (consumer APUs).
    #[arg(long = "adaptive-memory", default_value_t = false)]
    adaptive_memory: bool,

    /// Cauchy-Schwarz bucketed vocabulary head tolerance (`0` = lossless exact greedy/top-k;
    /// `0 < eps <= 0.5` = certified TV-bounded softmax `TV(p_approx, p_exact) <= eps`).
    #[arg(long = "vocab-prune-eps", value_parser = parse_vocab_prune_eps)]
    vocab_prune_eps: Option<f32>,

    /// Enable searching compatible with the OpenAI `web_search_options` setting. This loads the selected search embedding model for reranking web results.
    #[arg(long = "enable-search")]
    enable_search: bool,

    /// Select which built-in search embedding model to load (e.g., `embedding_gemma`).
    #[arg(long = "search-embedding-model")]
    search_embedding_model: Option<SearchEmbeddingModel>,

    /// Control thinking mode for interactive mode and models that support it.
    /// Use --thinking or --thinking true to force on, --thinking false to force off.
    /// Omit to defer to the chat template default.
    #[arg(long, num_args = 0..=1, default_missing_value = "true", value_parser = clap::value_parser!(bool))]
    thinking: Option<bool>,

    /// Port to serve MCP protocol on
    #[arg(long)]
    mcp_port: Option<u16>,

    /// MCP client configuration file path
    #[arg(long)]
    mcp_config: Option<String>,

    /// Request defaults: budgets, sampling, reasoning controls and the served model id.
    #[command(flatten)]
    defaults: Defaults,

    /// In-process Kai decision models (comma-separated specs, e.g. `kai=/data/kai-2,kai-1=/data/kai-1`).
    /// Env fallback: `HANZO_KAI_MODELS`.
    #[arg(long, value_delimiter = ',')]
    kai_models: Vec<String>,

    /// Directory containing Kai checkpoint(s) (`kai.json` or subdirectories `kai-2/`, `kai-1/`).
    /// Env fallback: `HANZO_KAI_MODELS_DIR`.
    #[arg(long)]
    kai_models_dir: Option<PathBuf>,

    /// Device for in-process Kai decisions (`gpu`, `cuda`, `metal`, `rocm`, `vulkan`, `cpu`).
    /// Env fallback: `HANZO_KAI_DEVICE`.
    #[arg(long)]
    kai_device: Option<String>,

    /// Explicit path to `libkai.so` / `libkai.dylib` / `kai.dll` (auto-discovered if omitted).
    /// Env fallback: `HANZO_KAI_LIB`.
    #[arg(long)]
    kai_lib: Option<PathBuf>,

    /// Optional context token reach override for Kai checkpoints.
    /// Env fallback: `HANZO_KAI_REACH`.
    #[arg(long)]
    kai_reach: Option<usize>,

    /// Optional Zen7 OpenAI-compatible URL for `zkai-2` causal escalation (defaults to this server).
    /// Env fallback: `HANZO_ZEN7_URL`.
    #[arg(long)]
    kai_zen7_url: Option<String>,

    /// Optional Zen7 served model ID for `zkai-2` causal escalation.
    /// Env fallback: `HANZO_ZEN7_MODEL`.
    #[arg(long)]
    kai_zen7_model: Option<String>,
}

fn parse_token_source(s: &str) -> Result<TokenSource, String> {
    s.parse()
}

fn parse_cache_type(s: &str) -> Result<PagedCacheType, String> {
    s.parse()
}

/// Load MCP configuration from file path or environment variable
fn load_mcp_config(mcp_config_path: Option<&str>) -> Result<Option<McpClientConfig>> {
    let config_path = if let Some(path) = mcp_config_path {
        Some(path.to_string())
    } else {
        // Check environment variable if no CLI arg provided
        std::env::var("MCP_CONFIG_PATH").ok()
    };

    if let Some(path) = config_path {
        match std::fs::read_to_string(&path) {
            Ok(config_content) => {
                match serde_json::from_str::<McpClientConfig>(&config_content) {
                    Ok(config) => {
                        // Validate configuration
                        if let Err(e) = validate_mcp_config(&config) {
                            error!("MCP configuration validation failed: {}", e);
                            anyhow::bail!("Invalid MCP configuration: {}", e);
                        }

                        info!("Loaded and validated MCP configuration from {}", path);
                        info!("Configured {} MCP servers", config.servers.len());
                        Ok(Some(config))
                    }
                    Err(e) => {
                        error!("Failed to parse MCP configuration: {}", e);
                        error!("Please check your JSON syntax and ensure it matches the MCP configuration schema");
                        anyhow::bail!("Invalid MCP configuration format: {}", e);
                    }
                }
            }
            Err(e) => {
                error!("Failed to read MCP configuration file {}: {}", path, e);
                error!("Please ensure the file exists and is readable");
                anyhow::bail!("Cannot read MCP configuration file: {}", e);
            }
        }
    } else {
        Ok(None)
    }
}

/// Validate MCP configuration for common issues
fn validate_mcp_config(config: &McpClientConfig) -> Result<()> {
    use std::collections::HashSet;

    // Check for duplicate server IDs
    let mut seen_ids = HashSet::new();
    for server in &config.servers {
        if !seen_ids.insert(&server.id) {
            anyhow::bail!("Duplicate server ID: {}", server.id);
        }

        // Validate server ID format
        if !server
            .id
            .chars()
            .all(|c| c.is_alphanumeric() || c == '-' || c == '_')
        {
            anyhow::bail!(
                "Invalid server ID '{}': must contain only alphanumeric, hyphen, underscore",
                server.id
            );
        }

        // Validate URLs for HTTP/WebSocket sources
        match &server.source {
            hanzo_engine::McpServerSource::Http { url, .. }
            | hanzo_engine::McpServerSource::WebSocket { url, .. } => {
                // Basic URL validation - check for scheme
                if !url.starts_with("http://")
                    && !url.starts_with("https://")
                    && !url.starts_with("ws://")
                    && !url.starts_with("wss://")
                {
                    anyhow::bail!("Invalid URL for server '{}': must start with http://, https://, ws://, or wss://", server.id);
                }
                if url.len() < 10 {
                    anyhow::bail!("Invalid URL for server '{}': URL too short", server.id);
                }
            }
            hanzo_engine::McpServerSource::Process { command, .. } => {
                if command.is_empty() {
                    anyhow::bail!("Empty command for server '{}'", server.id);
                }
            }
        }
    }

    // Validate global settings
    if let Some(timeout) = config.tool_timeout_secs {
        if timeout == 0 {
            anyhow::bail!("tool_timeout_secs must be greater than 0");
        }
    }

    if let Some(max_calls) = config.max_concurrent_calls {
        if max_calls == 0 {
            anyhow::bail!("max_concurrent_calls must be greater than 0");
        }
    }

    Ok(())
}

/// Configuration for a single model in a multi-model setup (parsing format)
#[derive(Clone, serde::Deserialize)]
struct ModelConfigParsed {
    /// Model selector
    #[serde(flatten)]
    model: ModelSelected,
    /// Optional alias used as the API model ID
    alias: Option<String>,
    /// Model-specific chat template
    chat_template: Option<String>,
    /// Model-specific JINJA template
    jinja_explicit: Option<String>,
    /// Model-specific device layers
    num_device_layers: Option<Vec<String>>,
    /// Model-specific in-situ quantization
    in_situ_quant: Option<String>,
    /// Hugging Face revision to load (a commit pins the weights); `main` when unset
    revision: Option<String>,
}

/// Load multi-model configuration from file
fn load_multi_model_config(config_path: &str) -> Result<Vec<ModelConfig>> {
    let config_content = std::fs::read_to_string(config_path).map_err(|e| {
        anyhow::anyhow!(
            "Failed to read multi-model config file {}: {}",
            config_path,
            e
        )
    })?;

    let configs_parsed: HashMap<String, ModelConfigParsed> = serde_json::from_str(&config_content)
        .map_err(|e| anyhow::anyhow!("Failed to parse multi-model config: {}", e))?;

    if configs_parsed.is_empty() {
        anyhow::bail!("Multi-model configuration file is empty");
    }

    let mut configs = Vec::new();
    for (model_id, parsed_config) in configs_parsed {
        let config = ModelConfig {
            model_id,
            alias: parsed_config.alias,
            model: parsed_config.model,
            chat_template: parsed_config.chat_template,
            jinja_explicit: parsed_config.jinja_explicit,
            num_device_layers: parsed_config.num_device_layers,
            in_situ_quant: parsed_config.in_situ_quant,
            revision: parsed_config.revision,
        };
        configs.push(config);
    }

    info!(
        "Loaded multi-model configuration with {} models",
        configs.len()
    );
    Ok(configs)
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    let defaults = args.defaults.clone().validated()?;

    // Prevent Windows handheld/laptop panel-sleep from tripping a 15W APU TDP throttle on Windows handhelds/laptops.
    let _display_wake_guard = WindowsDisplayWakeGuard::acquire();

    args.low_mem.apply();
    if args.no_page_cache {
        hanzo_ml::quantized::expert_stream::set_no_page_cache(true);
    }
    if args.adaptive_memory {
        hanzo_ml::quantized::expert_stream::set_adaptive_memory(true);
        hanzo_ml::quantized::expert_stream::set_enabled(true);
    }
    if let Some(bytes) = args.mem_budget {
        hanzo_ml::quantized::expert_stream::set_budget_bytes(Some(bytes));
        hanzo_ml::quantized::expert_stream::set_enabled(true);
    } else if args.stream_experts {
        hanzo_ml::quantized::expert_stream::set_enabled(true);
    }
    hanzo_engine::set_vocab_prune_eps(args.vocab_prune_eps);

    initialize_logging();

    warn!("hanzo-server is deprecated. Please use `hanzo serve` from hanzo-cli instead.");

    // Load MCP configuration if provided
    let mcp_config = load_mcp_config(args.mcp_config.as_deref())?;

    let paged_attn = configure_paged_attn_from_flags(args.paged_attn, args.no_paged_attn)?;

    let hanzo = match args.model {
        ModelSelected::MultiModel {
            config,
            default_model_id,
        } => {
            if defaults.has_served_names() {
                anyhow::bail!("--served-model-name names one model; a multi-model config names each with its model_id");
            }
            // Multi-model mode
            let model_configs = load_multi_model_config(&config)?;

            let mut builder = ServerBuilder::new()
                .with_max_seqs(args.max_seqs)
                .with_no_kv_cache(args.no_kv_cache)
                .with_token_source(args.token_source)
                .with_interactive_mode(args.interactive_mode)
                .with_prefix_cache_n(args.prefix_cache_n)
                .set_paged_attn(paged_attn)
                .with_cpu(args.cpu)
                .with_enable_search(args.enable_search)
                .with_seed_optional(args.seed)
                .with_log_optional(args.log)
                .with_mcp_config_optional(mcp_config)
                .with_paged_attn_cache_type(args.cache_type.unwrap_or_default());

            // Add models to builder
            for config in model_configs {
                builder = builder.add_model_config(config);
            }

            // Set default model if specified
            if let Some(default_id) = default_model_id {
                builder = builder.with_default_model_id(default_id);
            }

            if let Some(model) = args.search_embedding_model {
                builder = builder.with_search_embedding_model(model);
            }

            builder.build_multi_model().await?
        }
        model => {
            // Single-model mode
            let mut builder = ServerBuilder::new()
                .with_model(model)
                .with_max_seqs(args.max_seqs)
                .with_no_kv_cache(args.no_kv_cache)
                .with_token_source(args.token_source)
                .with_interactive_mode(args.interactive_mode)
                .with_prefix_cache_n(args.prefix_cache_n)
                .set_paged_attn(paged_attn)
                .with_cpu(args.cpu)
                .with_enable_search(args.enable_search)
                .with_seed_optional(args.seed)
                .with_log_optional(args.log)
                .with_chat_template_optional(args.chat_template)
                .with_jinja_explicit_optional(args.jinja_explicit)
                .with_num_device_layers_optional(args.num_device_layers)
                .with_in_situ_quant_optional(args.in_situ_quant)
                .with_paged_attn_gpu_mem_optional(args.paged_attn_gpu_mem)
                .with_paged_attn_gpu_mem_usage_optional(args.paged_attn_gpu_mem_usage)
                .with_paged_ctxt_len_optional(args.paged_ctxt_len)
                .with_paged_attn_block_size_optional(args.paged_attn_block_size)
                .with_mcp_config_optional(mcp_config)
                .with_model_id_override_optional(defaults.primary_served_name().map(str::to_string))
                .with_paged_attn_cache_type(args.cache_type.unwrap_or_default());

            if let Some(model) = args.search_embedding_model {
                builder = builder.with_search_embedding_model(model);
            }

            let hanzo = builder.build().await?;
            if let Some(primary) = defaults.primary_served_name() {
                for extra in defaults.extra_served_names() {
                    hanzo
                        .register_model_alias(extra.clone(), primary)
                        .map_err(anyhow::Error::msg)?;
                }
            }
            hanzo
        }
    };

    // TODO: refactor this
    let search_embedding_model =
        get_search_embedding_model(args.enable_search, args.search_embedding_model);

    if args.interactive_mode {
        interactive_mode(hanzo, search_embedding_model.is_some(), args.thinking).await;
        return Ok(());
    }

    if !args.interactive_mode && args.port.is_none() && args.mcp_port.is_none() {
        anyhow::bail!("Interactive mode was not specified, so expected port to be specified. Perhaps you forgot `-i` or `--port` or `--mcp-port`?")
    }

    let mcp_port = if let Some(port) = args.mcp_port {
        let host = args
            .serve_ip
            .clone()
            .unwrap_or_else(|| "0.0.0.0".to_string());
        info!("MCP server listening on http://{host}:{port}/mcp.");
        info!("MCP protocol version is {}.", LATEST_PROTOCOL_VERSION);
        let mcp_server =
            mcp_server::create_http_mcp_server(hanzo.clone(), defaults.clone(), host, port);

        tokio::spawn(async move {
            if let Err(e) = mcp_server.await {
                eprintln!("MCP server error: {e}");
            }
        })
    } else {
        tokio::spawn(async {})
    };

    let oai_port = if let Some(port) = args.port {
        let ip = args
            .serve_ip
            .clone()
            .unwrap_or_else(|| "0.0.0.0".to_string());

        // Create listener early to validate address before model loading
        let listener = tokio::net::TcpListener::bind(format!("{ip}:{port}")).await?;

        let default_zen7_model = defaults
            .primary_served_name()
            .map(str::to_string)
            .or_else(|| hanzo.get_default_model_id().ok().flatten());
        let kai_cfg = KaiConfig {
            models: args.kai_models,
            models_dir: args.kai_models_dir,
            device: args.kai_device,
            library: args.kai_lib,
            reach: args.kai_reach,
            zen7_url: args.kai_zen7_url,
            zen7_model: args.kai_zen7_model,
            ..Default::default()
        }
        .with_env_fallbacks()
        .with_server_defaults(args.cpu, port, default_zen7_model);
        let kai_runtime = if kai_cfg.is_enabled() {
            let rt = tokio::task::spawn_blocking(move || KaiRuntime::load(&kai_cfg)).await??;
            let ids: Vec<&str> = rt.models().iter().map(|m| m.id.as_str()).collect();
            info!(
                "Kai in-process decisions loaded from {}: [{}]",
                rt.library_path().display(),
                ids.join(", ")
            );
            Some(rt)
        } else {
            None
        };

        let app = RouterBuilder::new()
            .with_hanzo(hanzo)
            .with_defaults(defaults)
            .with_kai_optional(kai_runtime)
            .build()
            .await?;

        info!("OpenAI-compatible server listening on http://{ip}:{port}.");

        tokio::spawn(async move {
            if let Err(e) = axum::serve(listener, app).await {
                eprintln!("OpenAI server error: {e}");
            }
        })
    } else {
        tokio::spawn(async {})
    };

    let (_, _) = join!(oai_port, mcp_port);

    Ok(())
}

fn parse_vocab_prune_eps(raw: &str) -> std::result::Result<f32, String> {
    let v: f32 = raw
        .trim()
        .parse()
        .map_err(|_| format!("invalid --vocab-prune-eps `{raw}` (expected float in 0.0..=0.5)"))?;
    if !v.is_finite() || !(0.0..=0.5).contains(&v) {
        return Err(format!(
            "--vocab-prune-eps must be finite and in 0.0..=0.5, got {v}"
        ));
    }
    Ok(v)
}

fn parse_low_mem(
    raw: &str,
) -> std::result::Result<hanzo_ml::quantized::expert_stream::LowMemoryProfile, String> {
    hanzo_ml::quantized::expert_stream::LowMemoryProfile::parse(raw)
}

fn parse_mem_budget(raw: &str) -> std::result::Result<u64, String> {
    let s = raw.trim().to_ascii_uppercase();
    let (num_str, mult): (&str, f64) = if let Some(v) = s.strip_suffix("GIB").or_else(|| s.strip_suffix("GB")).or_else(|| s.strip_suffix('G')) {
        (v, 1024.0 * 1024.0 * 1024.0)
    } else if let Some(v) = s.strip_suffix("MIB").or_else(|| s.strip_suffix("MB")).or_else(|| s.strip_suffix('M')) {
        (v, 1024.0 * 1024.0)
    } else if let Some(v) = s.strip_suffix("KIB").or_else(|| s.strip_suffix("KB")).or_else(|| s.strip_suffix('K')) {
        (v, 1024.0)
    } else if let Some(v) = s.strip_suffix('B') {
        (v, 1.0)
    } else {
        (s.as_str(), 1.0)
    };
    let val: f64 = num_str
        .trim()
        .parse()
        .map_err(|_| format!("invalid --mem-budget `{raw}` (expected e.g. `256M`, `2G`)"))?;
    if !val.is_finite() || val <= 0.0 {
        return Err(format!("--mem-budget `{raw}` must be > 0"));
    }
    Ok((val * mult) as u64)
}

struct WindowsDisplayWakeGuard;

impl WindowsDisplayWakeGuard {
    fn acquire() -> Self {
        #[cfg(windows)]
        {
            const ES_CONTINUOUS: u32 = 0x8000_0000;
            const ES_SYSTEM_REQUIRED: u32 = 0x0000_0001;
            const ES_DISPLAY_REQUIRED: u32 = 0x0000_0002;
            extern "system" {
                fn SetThreadExecutionState(es_flags: u32) -> u32;
            }
            unsafe {
                let _ = SetThreadExecutionState(
                    ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED,
                );
            }
        }
        Self
    }
}

impl Drop for WindowsDisplayWakeGuard {
    fn drop(&mut self) {
        #[cfg(windows)]
        {
            const ES_CONTINUOUS: u32 = 0x8000_0000;
            extern "system" {
                fn SetThreadExecutionState(es_flags: u32) -> u32;
            }
            unsafe {
                let _ = SetThreadExecutionState(ES_CONTINUOUS);
            }
        }
    }
}
