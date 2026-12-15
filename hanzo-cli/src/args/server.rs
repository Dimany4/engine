//! Server configuration options

use clap::Args;
use hanzo_server_core::decisions::KaiConfig;
use hanzo_server_core::defaults::Defaults;
use serde::Deserialize;
use std::path::PathBuf;

/// HTTP server configuration
#[derive(Args, Clone, Deserialize)]
pub struct ServerOptions {
    /// HTTP server port
    #[arg(short = 'p', long, default_value_t = 1234)]
    #[serde(default = "default_port")]
    pub port: u16,

    /// Bind address
    #[arg(long, default_value = "0.0.0.0")]
    #[serde(default = "default_host")]
    pub host: String,

    /// Disable the built-in web UI (served at /ui by default).
    #[arg(long)]
    #[serde(default)]
    pub no_ui: bool,

    /// Disable mDNS/DNS-SD advertisement of this engine on the local network.
    #[arg(long)]
    #[serde(default)]
    pub no_advertise: bool,

    /// Default maximum tool-call rounds for the agentic loop.
    /// Per-request values from the HTTP API override this. Safety cap: 256 if unset.
    #[arg(long)]
    #[serde(default)]
    pub max_tool_rounds: Option<usize>,

    /// URL to POST tool calls to for server-side execution.
    /// For security, this is only configurable server-side (not per-request via HTTP API).
    #[arg(long)]
    #[serde(default)]
    pub tool_dispatch_url: Option<String>,

    /// Request defaults: budgets, sampling, reasoning controls and the served model id.
    #[command(flatten)]
    #[serde(flatten)]
    pub defaults: Defaults,

    /// In-process Kai decision models (comma-separated specs, e.g. `kai=/data/kai-2,kai-1=/data/kai-1`,
    /// or a checkpoint directory). Loads `libkai` in-process and serves `/v1/decisions` & `/v1/ai/decisions`.
    /// Env fallback: `HANZO_KAI_MODELS`.
    #[arg(long, value_delimiter = ',')]
    #[serde(default)]
    pub kai_models: Vec<String>,

    /// Directory containing Kai checkpoint(s) (`kai.json` or subdirectories `kai-2/`, `kai-1/`).
    /// Env fallback: `HANZO_KAI_MODELS_DIR`.
    #[arg(long)]
    #[serde(default)]
    pub kai_models_dir: Option<PathBuf>,

    /// Device for in-process Kai decisions (`gpu`, `cuda`, `metal`, `rocm`, `vulkan`, `cpu`).
    /// Env fallback: `HANZO_KAI_DEVICE`.
    #[arg(long)]
    #[serde(default)]
    pub kai_device: Option<String>,

    /// Explicit path to `libkai.so` / `libkai.dylib` / `kai.dll` (auto-discovered if omitted).
    /// Env fallback: `HANZO_KAI_LIB`.
    #[arg(long)]
    #[serde(default)]
    pub kai_lib: Option<PathBuf>,

    /// Optional context token reach override for Kai checkpoints.
    /// Env fallback: `HANZO_KAI_REACH`.
    #[arg(long)]
    #[serde(default)]
    pub kai_reach: Option<usize>,

    /// Optional Zen7 OpenAI-compatible URL for `zkai-2` causal escalation (defaults to this server).
    /// Env fallback: `HANZO_ZEN7_URL`.
    #[arg(long)]
    #[serde(default)]
    pub kai_zen7_url: Option<String>,

    /// Optional Zen7 served model ID for `zkai-2` causal escalation.
    /// Env fallback: `HANZO_ZEN7_MODEL`.
    #[arg(long)]
    #[serde(default)]
    pub kai_zen7_model: Option<String>,
}

impl ServerOptions {
    /// Build a [`KaiConfig`] from CLI flags merged with environment variable fallbacks.
    pub fn to_kai_config(&self) -> KaiConfig {
        KaiConfig {
            models: self.kai_models.clone(),
            models_dir: self.kai_models_dir.clone(),
            device: self.kai_device.clone(),
            library: self.kai_lib.clone(),
            reach: self.kai_reach,
            zen7_url: self.kai_zen7_url.clone(),
            zen7_model: self.kai_zen7_model.clone(),
            ..Default::default()
        }
        .with_env_fallbacks()
    }
}

impl Default for ServerOptions {
    fn default() -> Self {
        Self {
            port: 1234,
            host: "0.0.0.0".to_string(),
            no_ui: false,
            no_advertise: false,
            max_tool_rounds: None,
            tool_dispatch_url: None,
            defaults: Defaults::default(),
            kai_models: Vec::new(),
            kai_models_dir: None,
            kai_device: None,
            kai_lib: None,
            kai_reach: None,
            kai_zen7_url: None,
            kai_zen7_model: None,
        }
    }
}

fn default_port() -> u16 {
    1234
}

fn default_host() -> String {
    "0.0.0.0".to_string()
}
