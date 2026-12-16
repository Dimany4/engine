//! Configuration file loading for hanzo-cli
//!
//! Supports a full TOML configuration that mirrors the CLI options while
//! allowing multiple models without aliases.

use anyhow::{Context, Result};
use serde::Deserialize;
use std::path::{Path, PathBuf};

use crate::args::{
    AdapterOptions, CacheOptions, DeviceOptions, FormatOptions, GlobalOptions, ModelSourceOptions,
    ModelType, MultimodalOptions, PagedAttentionOptions, QuantizationOptions, RuntimeOptions,
    SandboxOptions, ServerOptions,
};
use hanzo_engine::{ModelDType, NormalLoaderType, TokenSource};

#[derive(Deserialize)]
#[serde(tag = "command", rename_all = "kebab-case")]
pub enum CliConfig {
    // Both boxed: each is hundreds of bytes, and the server's options make them differ by more
    // than clippy's large_enum_variant allows.
    Serve(Box<ServeConfig>),
    Run(Box<RunConfig>),
}

#[derive(Deserialize, Default)]
pub struct ServeConfig {
    #[serde(default)]
    pub global: GlobalOptionsToml,
    #[serde(default)]
    pub runtime: RuntimeOptions,
    #[serde(default)]
    pub server: ServerOptions,
    #[serde(default)]
    pub paged_attn: PagedAttentionOptions,
    #[serde(default)]
    pub sandbox: SandboxOptions,
    #[serde(default)]
    pub models: Vec<ModelEntry>,
    #[serde(default)]
    pub default_model_id: Option<String>,
    /// Optional in-process Kai decisions runtime (`[kai]`).
    #[serde(default)]
    pub kai: hanzo_server_core::decisions::KaiConfig,
}

#[derive(Deserialize, Default)]
pub struct RunConfig {
    #[serde(default)]
    pub global: GlobalOptionsToml,
    #[serde(default)]
    pub runtime: RuntimeOptions,
    #[serde(default)]
    pub paged_attn: PagedAttentionOptions,
    #[serde(default)]
    pub sandbox: SandboxOptions,
    #[serde(default)]
    pub models: Vec<ModelEntry>,
    #[serde(default, alias = "enable_thinking")]
    pub thinking: Option<bool>,
}

#[derive(Deserialize, Default, Clone)]
pub struct GlobalOptionsToml {
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub log: Option<PathBuf>,
    #[serde(default)]
    pub token_source: Option<String>,
}

#[derive(Deserialize, Clone, Copy)]
#[serde(rename_all = "kebab-case")]
pub enum ModelKind {
    Auto,
    Text,
    Multimodal,
    Diffusion,
    Speech,
    Embedding,
}

#[derive(Deserialize, Clone)]
pub struct ModelEntry {
    pub kind: ModelKind,
    pub model_id: String,
    /// Optional public API name exposed via `/v1/models` (e.g. `"zen7"`, `"zen7-mini"`,
    /// `"zen7-coder"`, `"zen7-cyber"` when `model_id` is a local directory or HF repo).
    #[serde(default, alias = "served_name")]
    pub alias: Option<String>,
    #[serde(default)]
    pub tokenizer: Option<PathBuf>,
    #[serde(default)]
    pub arch: Option<NormalLoaderType>,
    #[serde(default)]
    pub dtype: ModelDType,
    #[serde(default)]
    pub format: FormatOptions,
    #[serde(default)]
    pub adapter: AdapterOptions,
    #[serde(default)]
    pub quantization: QuantizationOptions,
    #[serde(default)]
    pub device: DeviceOptionsToml,
    #[serde(default)]
    pub multimodal: MultimodalOptions,
    #[serde(default)]
    pub chat_template: Option<PathBuf>,
    #[serde(default)]
    pub jinja_explicit: Option<PathBuf>,
    /// Path to a MatFormer slice config. Only meaningful for MatFormer-trained models like Gemma 3n.
    #[serde(default)]
    pub matformer_config_path: Option<PathBuf>,
    /// Named slice to load from the MatFormer config.
    #[serde(default)]
    pub matformer_slice_name: Option<String>,
}

#[derive(Deserialize, Default, Clone)]
pub struct DeviceOptionsToml {
    #[serde(default)]
    pub cpu: Option<bool>,
    #[serde(default)]
    pub device_layers: Option<Vec<String>>,
    #[serde(default)]
    pub topology: Option<PathBuf>,
    #[serde(default)]
    pub hf_cache: Option<PathBuf>,
    #[serde(default)]
    pub max_seq_len: Option<usize>,
    #[serde(default)]
    pub max_batch_size: Option<usize>,
}

pub fn load_cli_config(path: &Path) -> Result<CliConfig> {
    if path
        .extension()
        .and_then(|ext| ext.to_str())
        .map(|ext| ext.eq_ignore_ascii_case("toml"))
        != Some(true)
    {
        anyhow::bail!("hanzo-cli config files must be .toml");
    }

    let contents = std::fs::read_to_string(path)
        .with_context(|| format!("Failed to read config file {}", path.to_string_lossy()))?;

    let config: CliConfig =
        toml::from_str(&contents).context("Failed to parse TOML config file")?;
    validate_config(&config)?;
    Ok(config)
}

fn validate_config(config: &CliConfig) -> Result<()> {
    let (models, default_model_id) = match config {
        CliConfig::Serve(cfg) => (&cfg.models, cfg.default_model_id.as_ref()),
        CliConfig::Run(cfg) => (&cfg.models, None),
    };

    if models.is_empty() {
        anyhow::bail!("Config must define at least one model in [[models]]");
    }

    if let Some(default_id) = default_model_id {
        let has_model = models.iter().any(|model| {
            model.model_id == *default_id || model.alias.as_deref() == Some(default_id.as_str())
        });
        if !has_model {
            anyhow::bail!(
                "default_model_id '{}' does not match any model_id or alias in [[models]]",
                default_id
            );
        }
    }

    let mut cpu_setting: Option<bool> = None;
    for model in models {
        if let Some(cpu) = model.device.cpu {
            match cpu_setting {
                None => cpu_setting = Some(cpu),
                Some(existing) if existing != cpu => {
                    anyhow::bail!(
                        "cpu must be consistent across all models (found both true and false)"
                    );
                }
                _ => {}
            }
        }
    }

    Ok(())
}

impl GlobalOptionsToml {
    pub fn to_global_options(&self) -> Result<GlobalOptions> {
        let token_source = match &self.token_source {
            Some(value) => value
                .parse()
                .map_err(|err| anyhow::anyhow!("Invalid token_source: {err}"))?,
            None => TokenSource::CacheToken,
        };

        Ok(GlobalOptions {
            seed: self.seed,
            log: self.log.clone(),
            token_source,
            verbose: 0,
        })
    }
}

impl DeviceOptionsToml {
    pub fn to_device_options(&self, cpu: bool) -> DeviceOptions {
        let defaults = DeviceOptions::default();
        DeviceOptions {
            cpu,
            device_layers: self.device_layers.clone(),
            topology: self.topology.clone(),
            hf_cache: self.hf_cache.clone(),
            max_seq_len: self.max_seq_len.unwrap_or(defaults.max_seq_len),
            max_batch_size: self.max_batch_size.unwrap_or(defaults.max_batch_size),
        }
    }
}

impl ModelEntry {
    pub fn to_model_type(&self, cpu: bool) -> ModelType {
        let model = ModelSourceOptions {
            model_id: self.model_id.clone(),
            tokenizer: self.tokenizer.clone(),
            arch: self.arch.clone(),
            dtype: self.dtype,
        };

        let device = self.device.to_device_options(cpu);
        let cache = CacheOptions::default();

        match self.kind {
            ModelKind::Auto => ModelType::Auto {
                model,
                format: self.format.clone(),
                adapter: self.adapter.clone(),
                quantization: self.quantization.clone(),
                device,
                cache,
                multimodal: self.multimodal.clone(),
            },
            ModelKind::Text => ModelType::Text {
                model,
                format: self.format.clone(),
                adapter: self.adapter.clone(),
                quantization: self.quantization.clone(),
                device,
                cache,
            },
            ModelKind::Multimodal => ModelType::Multimodal {
                model,
                format: self.format.clone(),
                adapter: self.adapter.clone(),
                quantization: self.quantization.clone(),
                device,
                cache,
                multimodal: self.multimodal.clone(),
            },
            ModelKind::Diffusion => ModelType::Diffusion { model, device },
            ModelKind::Speech => ModelType::Speech { model, device },
            ModelKind::Embedding => ModelType::Embedding {
                model,
                format: self.format.clone(),
                quantization: self.quantization.clone(),
                device,
                cache,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;
    use crate::args::SandboxProfileArg;

    /// The shipped example is the only config most people start from, and nothing else loads it.
    #[test]
    fn example_cli_config_loads_with_its_sandbox_profile() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../examples/cli-config.toml");
        let CliConfig::Serve(cfg) = load_cli_config(&path).expect("example config must load")
        else {
            panic!("the example is a serve config");
        };
        assert_eq!(cfg.sandbox.profile, Some(SandboxProfileArg::Developer));
        assert_eq!(cfg.sandbox.max_cpu_secs, Some(600));
        assert!(
            cfg.sandbox.network.is_none(),
            "network is left to the profile"
        );
    }

    #[test]
    fn multi_model_zen7_gguf_toml_parses_with_alias_default_and_no_xlora_order() {
        let toml_text = r#"
command = "serve"
default_model_id = "zen7"

[server]
host = "0.0.0.0"
port = 1234

[[models]]
kind = "text"
alias = "zen7"
model_id = "/data/models/zen7-gguf"
format = { format = "gguf", quantized_file = "Zen7-35B-A3B-Q4_K_M.gguf;Zen7-35B-A3B-PLE-Q8_0.gguf", tok_model_id = "/data/models/zen7-gguf" }

[[models]]
kind = "text"
alias = "zen7-coder"
model_id = "/data/models/zen7-gguf"
format = { format = "gguf", quantized_file = "Zen7-35B-A3B-Q4_K_M.gguf;Zen7-35B-A3B-PLE-Q8_0.gguf", tok_model_id = "/data/models/zen7-gguf" }
adapter = { lora = "/data/adapters/zen7-coder" }

[[models]]
kind = "text"
alias = "zen7-cyber"
model_id = "/data/models/zen7-gguf"
format = { format = "gguf", quantized_file = "Zen7-35B-A3B-Q4_K_M.gguf;Zen7-35B-A3B-PLE-Q8_0.gguf", tok_model_id = "/data/models/zen7-gguf" }
adapter = { lora = "/data/adapters/zen7-cyber" }

[[models]]
kind = "text"
alias = "zen7-mini"
model_id = "/data/models/zen7-mini-gguf"
format = { format = "gguf", quantized_file = "Zen7-Mini-35B-A3B-PQ2_0.gguf;Zen7-35B-A3B-PLE-Q8_0.gguf", tok_model_id = "/data/models/zen7-gguf" }
"#;
        let parsed: CliConfig = toml::from_str(toml_text).expect("TOML must parse");
        validate_config(&parsed).expect("default_model_id matching alias 'zen7' must validate");
        let CliConfig::Serve(cfg) = parsed else {
            panic!("expected serve config");
        };
        assert_eq!(cfg.models.len(), 4);
        assert_eq!(
            cfg.models[1].adapter.lora.as_deref(),
            Some("/data/adapters/zen7-coder")
        );
        assert!(cfg.models[1].adapter.xlora_order.is_none());
        assert!(!cfg.kai.is_enabled());
    }

    #[test]
    fn serve_toml_parses_optional_kai_section() {
        let toml_text = r#"
command = "serve"
default_model_id = "zen7"

[server]
host = "0.0.0.0"
port = 36900

[kai]
models = ["kai=/data/models/kai-2", "kai-1=/data/models/kai-1"]
device = "cuda"
library = "/usr/local/lib/libkai.so"
reach = 8192
zen7_model = "zen7"

[[models]]
kind = "text"
alias = "zen7"
model_id = "/data/models/zen7-gguf"
"#;
        let parsed: CliConfig = toml::from_str(toml_text).expect("TOML with [kai] must parse");
        validate_config(&parsed).expect("config with [kai] must validate");
        let CliConfig::Serve(cfg) = parsed else {
            panic!("expected serve config");
        };
        assert!(cfg.kai.is_enabled());
        assert_eq!(
            cfg.kai.models,
            vec!["kai=/data/models/kai-2", "kai-1=/data/models/kai-1"]
        );
        assert_eq!(cfg.kai.device.as_deref(), Some("cuda"));
        assert_eq!(
            cfg.kai.library.as_deref(),
            Some(Path::new("/usr/local/lib/libkai.so"))
        );
        assert_eq!(cfg.kai.reach, Some(8192));
        assert_eq!(cfg.kai.zen7_model.as_deref(), Some("zen7"));
    }
}
