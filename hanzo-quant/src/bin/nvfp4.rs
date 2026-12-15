//! `hanzo-nvfp4`: build and check ModelOpt-format NVFP4 checkpoints from BF16 shards, on the CPU.
//!
//! `amax` and `shard` are one pass each over the BF16 source, one shard at a time, so a source
//! never has to be on disk whole. `finish` writes the index and the quantization config.

use std::path::PathBuf;

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};
use hanzo_quant::modelopt::{
    config::quant_configs,
    convert::{convert_shard, table_scale, write_index, write_input_scales, InputScales},
    parity::{expert_parity, table_parity},
};

#[derive(Parser)]
#[command(version)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Print the largest magnitude of the n-gram tables in each shard, then the overall largest.
    Amax { shards: Vec<PathBuf> },
    /// Quantize one BF16 shard.
    Shard {
        src: PathBuf,
        dst: PathBuf,
        /// Largest magnitude over every n-gram table shard (the `amax` command).
        #[arg(long)]
        table_amax: Option<f32>,
    },
    /// Write the activation scales, the index and the quantization config of a directory of
    /// quantized shards.
    Finish {
        dir: PathBuf,
        /// JSON `{"gate_up": [..], "down": [..]}`, one activation scale per layer (`calibrate`).
        #[arg(long)]
        scales: PathBuf,
        /// The model's config.json, written back with its `quantization_config`.
        #[arg(long)]
        config: PathBuf,
    },
    /// Compare the quantizer with a reference ModelOpt checkpoint on some experts of one tensor.
    Parity {
        /// The BF16 shard holding the fused expert tensor.
        shard: PathBuf,
        /// `model.language_model.layers.N.mlp.experts.gate_up_proj` or `.down_proj`.
        tensor: String,
        reference: PathBuf,
        #[arg(long, value_delimiter = ',', default_value = "0,1,2,3")]
        experts: Vec<usize>,
    },
    /// Compare the n-gram table quantizer with a reference on one table tensor.
    TableParity {
        shard: PathBuf,
        /// `model.language_model.layers.N.ple.ple_embedding.ngram_embedding.shard_K.weight`.
        tensor: String,
        reference: PathBuf,
        /// Largest magnitude over every table shard (`amax`).
        #[arg(long)]
        amax: f32,
    },
}

fn main() -> Result<()> {
    match Cli::parse().cmd {
        Cmd::Amax { shards } => {
            let mut all = 0f32;
            for s in shards {
                let m = hanzo_quant::modelopt::convert::table_amax(&s)?;
                println!("{}\t{m}", s.display());
                all = all.max(m);
            }
            println!("amax\t{all}");
        }
        Cmd::Shard {
            src,
            dst,
            table_amax,
        } => {
            let names = convert_shard(&src, &dst, table_amax.map(table_scale))?;
            println!("{}\t{} tensors", dst.display(), names.len());
        }
        Cmd::Finish {
            dir,
            scales,
            config,
        } => {
            write_index(&dir)?;
            let n = write_input_scales(&dir, &InputScales::read(&scales)?)?;
            let mut cfg: serde_json::Value =
                serde_json::from_slice(&std::fs::read(&config).context("config")?)?;
            let text = cfg.get("text_config").unwrap_or(&cfg);
            let layer_types: Vec<String> =
                serde_json::from_value(text["layer_types"].clone()).context("layer_types")?;
            let ple = text["ple_layer_ids"]
                .as_array()
                .and_then(|a| a.first())
                .and_then(|v| v.as_u64())
                .context("ple_layer_ids")? as usize;
            // The checkpoint keeps the table in the layer before the one that mixes it in.
            let (q, hf) = quant_configs(
                &layer_types,
                ple.checked_sub(1)
                    .context("ple_layer_ids starts at layer 0")?,
                env!("CARGO_PKG_VERSION"),
            );
            cfg["quantization_config"] = q;
            std::fs::write(dir.join("config.json"), serde_json::to_vec_pretty(&cfg)?)?;
            std::fs::write(
                dir.join("hf_quant_config.json"),
                serde_json::to_vec_pretty(&hf)?,
            )?;
            println!("{n} input scales written");
        }
        Cmd::Parity {
            shard,
            tensor,
            reference,
            experts,
        } => {
            if !tensor.ends_with(".gate_up_proj") && !tensor.ends_with(".down_proj") {
                bail!("tensor must be a fused expert tensor");
            }
            let r = expert_parity(&shard, &tensor, &reference, &experts)?;
            println!("{}", serde_json::to_string_pretty(&r)?);
        }
        Cmd::TableParity {
            shard,
            tensor,
            reference,
            amax,
        } => {
            let r = table_parity(&shard, &tensor, &reference, amax)?;
            println!("{}", serde_json::to_string_pretty(&r)?);
        }
    }
    Ok(())
}
