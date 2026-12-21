//! `hanzo-cli` library & CLI runtime for `hanzo-engine`.
//!
//! Exposes [`embed`] (`serve_from_config`, `serve_from_args`, [`EmbeddedServerHandle`])
//! so daemons like `hanzod` can host `hanzo-engine` natively in-process without
//! duplicating CLI parsing, TOML loading, `[kai]` decision hosting, or `axum`
//! router setup.

mod args;
mod cluster;
mod commands;
pub mod config;
pub mod embed;
mod ui;

pub use config::{load_cli_config, CliConfig, ServeConfig};
pub use embed::{serve_from_args, serve_from_config, version, EmbeddedServerHandle};

use std::sync::OnceLock;

use anyhow::Result;
use clap::{CommandFactory, Parser};
use clap_complete::generate;
use tracing_subscriber::{prelude::*, EnvFilter};

static CUDA_DEVICE_ORDER_DEFAULTED: OnceLock<bool> = OnceLock::new();

fn resolve_cuda_device_order_default(existing: Option<&std::ffi::OsStr>) -> Option<&'static str> {
    if existing.is_some_and(|v| !v.is_empty()) {
        None
    } else {
        Some("PCI_BUS_ID")
    }
}

/// Default `CUDA_DEVICE_ORDER=PCI_BUS_ID` if unset in the process environment.
///
/// Must be called before CUDA initializes so `CUDA_VISIBLE_DEVICES=N` always matches
/// `nvidia-smi` GPU index `N` on multi-GPU hosts. Respects any non-empty user value
/// already present in the environment.
pub fn ensure_cuda_device_order() -> bool {
    *CUDA_DEVICE_ORDER_DEFAULTED.get_or_init(|| {
        let existing = std::env::var_os("CUDA_DEVICE_ORDER");
        if let Some(default) = resolve_cuda_device_order_default(existing.as_deref()) {
            std::env::set_var("CUDA_DEVICE_ORDER", default);
            true
        } else {
            false
        }
    })
}

/// Returns `true` if [`ensure_cuda_device_order`] set `CUDA_DEVICE_ORDER=PCI_BUS_ID`
/// as the CLI default (rather than inheriting an explicit user env var).
pub(crate) fn cuda_device_order_was_defaulted() -> bool {
    CUDA_DEVICE_ORDER_DEFAULTED.get().copied().unwrap_or(false)
}

use args::{resolve_model_type, resolve_quantize_model_type, CacheCommand, Cli, Command};
use commands::{
    run_bench, run_board, run_cache_delete, run_cache_list, run_calibrate, run_distill_cmd,
    run_doctor, run_eval, run_from_config, run_interactive, run_login, run_quantize, run_server,
    run_train, run_tune, run_tune_sweep, run_zen, BenchArgs, CalibrateArgs, DistillRunConfig,
    TrainRunConfig,
};

const LOG_TARGETS: &[&str] = &[
    "hanzo",
    "hanzo_audio",
    "hanzo_code_exec",
    "hanzo_engine",
    "hanzo_llm_mcp",
    "hanzo_paged_attn",
    "hanzo_quant",
    "hanzo_sandbox",
    "hanzo_server",
    "hanzo_server_core",
    "hanzo_train",
    "hanzo_vision",
];

/// Entrypoint for the standalone `hanzo-engine` CLI binary.
pub async fn run_main() -> Result<()> {
    ensure_cuda_device_order();
    let cli = Cli::parse();
    init_tracing(cli.global.verbose);

    match cli.command {
        Command::Serve {
            model_type,
            default_model,
            server,
            runtime,
            agent_options,
            sandbox,
        } => {
            let model_type = resolve_model_type(model_type, default_model)?;
            run_server(
                model_type,
                server,
                runtime,
                agent_options,
                sandbox,
                cli.global,
            )
            .await?;
        }

        Command::Run {
            model_type,
            default_model,
            runtime,
            agent_options,
            sandbox,
            thinking,
            input,
            image,
            video,
            audio,
        } => {
            let model_type = resolve_model_type(model_type, default_model)?;
            run_interactive(
                model_type,
                runtime,
                agent_options,
                sandbox,
                cli.global,
                thinking,
                input,
                image,
                video,
                audio,
            )
            .await?;
        }

        Command::Completions { shell } => {
            let mut cmd = Cli::command();
            let name = cmd.get_name().to_string();
            generate(shell, &mut cmd, name, &mut std::io::stdout());
        }

        Command::Quantize {
            model_type,
            default_quantize,
        } => {
            let model_type = resolve_quantize_model_type(model_type, default_quantize)?;
            run_quantize(model_type, cli.global).await?;
        }

        Command::Calibrate {
            gguf,
            tokenizer,
            corpus,
            out,
            samples,
            length,
        } => {
            run_calibrate(CalibrateArgs {
                gguf,
                tokenizer,
                corpus,
                out,
                samples,
                length,
            })?;
        }

        Command::FromConfig { file } => {
            run_from_config(file).await?;
        }

        Command::Cluster { action } => {
            cluster::run(action)?;
        }

        Command::Doctor { json } => {
            run_doctor(json)?;
        }

        Command::Tune {
            model_type,
            default_model,
            profile,
            json,
            emit_config,
            sweep,
        } => {
            if sweep.is_sweep_mode() {
                let model_type = if model_type.is_some() || default_model.model_id.is_some() {
                    Some(args::resolve_tune_model_type(model_type, default_model)?)
                } else {
                    None
                };
                run_tune_sweep(model_type, cli.global, profile, json, emit_config, sweep).await?;
            } else {
                let model_type = args::resolve_tune_model_type(model_type, default_model)?;
                run_tune(model_type, cli.global, profile, json, emit_config).await?;
            }
        }

        Command::Eval {
            url,
            model,
            cases,
            out,
            max_tokens,
            seed,
        } => {
            run_eval(&url, &model, &cases, &out, max_tokens, seed).await?;
        }

        Command::Merge {
            gguf,
            base,
            adapter,
            out,
            bind,
        } => {
            let report = hanzo_train::merge::merge(&gguf, &base, &adapter, &out, bind)?;
            println!(
                "{}: {} tensors merged, {} newly bound (base sha256:{}, tokenizer sha256:{}, adapter sha256:{})",
                out.display(),
                report.tensors,
                report.bound,
                &report.base_model_sha256[..12],
                &report.tokenizer_sha256[..12],
                &report.adapter_digest[..12]
            );
        }

        Command::Train {
            model,
            data,
            lora_rank,
            lora_alpha,
            lr,
            steps,
            batch_size,
            out,
            seed,
            sample_prompt,
            cpu,
            device,
            dtype,
            json,
        } => {
            args::refuse_zen(&model, "train")?;
            run_train(TrainRunConfig {
                model,
                data,
                lora_rank,
                lora_alpha,
                lr,
                steps,
                batch_size,
                out,
                seed,
                sample_prompt,
                cpu,
                device,
                dtype,
                json,
            })?;
        }

        Command::Distill {
            teacher,
            student,
            prompts,
            max_tokens,
            temperature,
            lora_rank,
            lora_alpha,
            lr,
            steps,
            batch_size,
            out,
            seed,
            sample_prompt,
        } => {
            args::refuse_zen(&teacher, "distill")?;
            args::refuse_zen(&student, "distill")?;
            run_distill_cmd(DistillRunConfig {
                teacher,
                student,
                prompts,
                max_tokens,
                temperature,
                lora_rank,
                lora_alpha,
                lr,
                steps,
                batch_size,
                out,
                seed,
                sample_prompt,
            })?;
        }

        Command::Login { token } => {
            run_login(token)?;
        }

        Command::Cache { cmd } => match cmd {
            CacheCommand::List => run_cache_list()?,
            CacheCommand::Delete { model_id } => run_cache_delete(&model_id)?,
        },

        Command::Zen { cmd, cpu } => run_zen(cmd, cpu)?,

        Command::Bench {
            model_type,
            default_model,
            runtime,
            prompt_len,
            gen_len,
            repetitions,
            concurrency,
            stochastic,
            json,
        } => {
            let model_type = resolve_model_type(model_type, default_model)?;
            let args = BenchArgs {
                prompt_len,
                gen_len,
                repetitions,
                concurrency,
                stochastic,
                json,
            };
            run_bench(model_type, runtime, cli.global, args).await?;
        }
        Command::Board { cmd } => run_board(cmd)?,
    }

    Ok(())
}

fn init_tracing(verbose: u8) {
    tracing_subscriber::registry()
        .with(EnvFilter::try_from_default_env().unwrap_or_else(|_| default_filter(verbose)))
        .with(tracing_subscriber::fmt::layer())
        .init();
}

fn default_filter(verbose: u8) -> EnvFilter {
    let (base, level) = match verbose {
        0 => ("warn", "info"),
        1 => ("warn", "debug"),
        _ => ("warn,hf_hub=info", "trace"),
    };
    LOG_TARGETS
        .iter()
        .fold(EnvFilter::new(base), |filter, target| {
            filter.add_directive(
                format!("{target}={level}")
                    .parse()
                    .expect("valid default log directive"),
            )
        })
}

#[cfg(test)]
mod cuda_device_order_tests {
    use super::resolve_cuda_device_order_default;
    use std::ffi::OsStr;

    #[test]
    fn defaults_to_pci_bus_id_when_unset_or_empty() {
        assert_eq!(resolve_cuda_device_order_default(None), Some("PCI_BUS_ID"));
        assert_eq!(
            resolve_cuda_device_order_default(Some(OsStr::new(""))),
            Some("PCI_BUS_ID")
        );
    }

    #[test]
    fn preserves_explicit_user_cuda_device_order() {
        assert_eq!(
            resolve_cuda_device_order_default(Some(OsStr::new("FASTEST_FIRST"))),
            None
        );
        assert_eq!(
            resolve_cuda_device_order_default(Some(OsStr::new("PCI_BUS_ID"))),
            None
        );
    }

    #[test]
    fn train_cli_parses_device_dtype_cpu_and_json_flags() {
        use super::{Cli, Command};
        use clap::Parser;
        use hanzo_train::{TrainDType, TrainDevice};
        use std::path::PathBuf;

        let cli = Cli::try_parse_from([
            "hanzo-engine",
            "train",
            "--model",
            "org/model",
            "--data",
            "train.jsonl",
            "--device",
            "cuda:1",
            "--dtype",
            "bf16",
            "--json",
        ])
        .unwrap();
        match cli.command {
            Command::Train {
                cpu,
                device,
                dtype,
                json,
                ..
            } => {
                assert!(!cpu);
                assert_eq!(device, Some(TrainDevice::Cuda(1)));
                assert_eq!(dtype, TrainDType::BF16);
                assert_eq!(json, Some(PathBuf::from("-")));
            }
            _ => panic!("expected Command::Train"),
        }

        let cli = Cli::try_parse_from([
            "hanzo-engine",
            "train",
            "--model",
            "org/model",
            "--data",
            "train.jsonl",
            "--cpu",
            "--dtype",
            "f32",
            "--json",
            "report.json",
        ])
        .unwrap();
        match cli.command {
            Command::Train {
                cpu,
                device,
                dtype,
                json,
                ..
            } => {
                assert!(cpu);
                assert_eq!(device, None);
                assert_eq!(dtype, TrainDType::F32);
                assert_eq!(json, Some(PathBuf::from("report.json")));
            }
            _ => panic!("expected Command::Train"),
        }

        // Contradictory --cpu and --device must be rejected.
        assert!(Cli::try_parse_from([
            "hanzo-engine",
            "train",
            "--model",
            "org/model",
            "--data",
            "train.jsonl",
            "--cpu",
            "--device",
            "cuda:0",
        ])
        .is_err());
    }
}
