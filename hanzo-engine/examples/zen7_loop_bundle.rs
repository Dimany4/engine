//! Bundles a zen7 loop adapter (`loop_adapter_mlx.safetensors` + `.json`) and, optionally, a trained
//! `pass_bias` into `zen7_loop_weights.safetensors`, and prints the `zen7_loop` block for config.json.
//!
//! `cargo run -p hanzo-engine --example zen7_loop_bundle -- <adapter dir> <out dir> [pass_bias.safetensors]`
//!
//! Without a trained `pass_bias` the bundle carries zeros, which is the published adapter alone.

use std::collections::BTreeMap;
use std::path::Path;

use safetensors::tensor::TensorView;
use safetensors::{Dtype, SafeTensors};
use sha2::{Digest, Sha256};

const PASS_BIAS_LAYERS: usize = 16;
const EXPERTS: usize = 256;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        return Err(
            "usage: zen7_loop_bundle <adapter dir> <out dir> [pass_bias.safetensors]".into(),
        );
    }
    let (dir, out) = (Path::new(&args[1]), Path::new(&args[2]));
    let meta: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("loop_adapter_mlx.json"))?)?;
    let passes = meta["num_passes"].as_u64().ok_or("num_passes")? as usize;
    let adapter = std::fs::read(dir.join("loop_adapter_mlx.safetensors"))?;
    let st = SafeTensors::deserialize(&adapter)?;

    let bias_bytes = match args.get(3) {
        Some(p) => {
            let raw = std::fs::read(p)?;
            let b = SafeTensors::deserialize(&raw)?;
            let t = b.tensor("pass_bias")?;
            if t.dtype() != Dtype::F32 || t.shape() != [passes - 1, PASS_BIAS_LAYERS, EXPERTS] {
                return Err(format!("pass_bias is {:?} {:?}", t.dtype(), t.shape()).into());
            }
            t.data().to_vec()
        }
        None => vec![0u8; (passes - 1) * PASS_BIAS_LAYERS * EXPERTS * 4],
    };

    let mut tensors: BTreeMap<String, TensorView<'_>> = BTreeMap::new();
    for name in st.names() {
        let t = st.tensor(name)?;
        tensors.insert(
            format!("zen7_loop.open_channel.{name}"),
            TensorView::new(t.dtype(), t.shape().to_vec(), t.data())?,
        );
    }
    tensors.insert(
        "zen7_loop.pass_bias".into(),
        TensorView::new(
            Dtype::F32,
            vec![passes - 1, PASS_BIAS_LAYERS, EXPERTS],
            &bias_bytes,
        )?,
    );
    let bytes = safetensors::serialize(tensors, None)?;
    std::fs::create_dir_all(out)?;
    std::fs::write(out.join("zen7_loop_weights.safetensors"), &bytes)?;
    let sha: String = Sha256::digest(&bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    let block = serde_json::json!({
        "weights_file": "zen7_loop_weights.safetensors",
        "num_passes": passes,
        "core_start": meta["core_start"],
        "core_end": meta["core_end"],
        "mixer_layers": meta["mixer_layers"],
        "s_hat_mode": meta["s_hat_mode"],
        "delta_rms_match": meta["delta_rms_match"],
        "pass_bias_shape": [passes - 1, PASS_BIAS_LAYERS, EXPERTS],
        "sha256": sha,
    });
    println!("{}", serde_json::to_string_pretty(&block)?);
    Ok(())
}
