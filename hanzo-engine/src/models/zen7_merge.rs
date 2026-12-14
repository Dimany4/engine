//! Merge-out: a checkpoint with an adapter folded in, as BF16 shards. Quantized weights
//! (NVFP4 with block scales, block FP8) are dequantized and lose their scale tensors; adapted
//! weights get `scale * B A` added in F32 before the BF16 rounding; everything else is copied.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use hanzo_ml::{DType, Device, Result, Tensor};
use hanzo_quant::blockwise_fp8::fp8_blockwise_dequantize;
use hanzo_quant::nvfp4::ops::nvfp4_dequantize;

use crate::models::zen6::PREFIX;
use crate::models::zen7_lora::{merged_delta, Adapter};

/// How the merged routed experts are written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Experts {
    /// Dense BF16, like every other merged weight.
    Bf16,
    /// Re-quantized to NVFP4 (ModelOpt layout: packed codes, E4M3 block scales, one F32 global
    /// per projection, gate and up sharing theirs), keeping each expert's `input_scale`.
    Nvfp4,
}

#[derive(Debug, Default)]
pub struct Report {
    pub shards: Vec<PathBuf>,
    pub dequantized: usize,
    pub merged: usize,
    pub copied: usize,
    /// Adapter modules that matched no checkpoint tensor.
    pub unmatched: Vec<String>,
    pub requantized: usize,
}

const FP8_BLOCK: usize = 128;

/// The adapter module a checkpoint weight name belongs to, and its expert, if any:
/// `<PREFIX>layers.L.<module>.weight` or `<PREFIX>layers.L.mlp.experts.E.<proj>.weight`.
fn module_of(name: &str) -> Option<(String, Option<usize>)> {
    let rest = name.strip_prefix(PREFIX)?.strip_suffix(".weight")?;
    let layer_rest = rest.strip_prefix("layers.")?;
    let (layer, tail) = layer_rest.split_once('.')?;
    if let Some(t) = tail.strip_prefix("mlp.experts.") {
        let (e, proj) = t.split_once('.')?;
        return Some((
            format!("layers.{layer}.mlp.switch_mlp.{proj}"),
            Some(e.parse().ok()?),
        ));
    }
    Some((format!("layers.{layer}.{tail}"), None))
}

/// The quantized weight's scale tensors, which a dequantized weight no longer has.
const COMPANIONS: [&str; 4] = [
    "weight_scale_inv",
    "weight_scale",
    "weight_scale_2",
    "input_scale",
];

fn dequantize(name: &str, shard: &HashMap<String, Tensor>) -> Result<Option<Tensor>> {
    let Some(prefix) = name.strip_suffix(".weight") else {
        return Ok(None);
    };
    let w = &shard[name];
    let sibling = |s: &str| shard.get(&format!("{prefix}.{s}"));
    match w.dtype() {
        DType::F8E4M3 => {
            let Some(inv) = sibling("weight_scale_inv") else {
                return Ok(None);
            };
            fp8_blockwise_dequantize(w, inv, vec![FP8_BLOCK, FP8_BLOCK], DType::F32).map(Some)
        }
        DType::U8 => {
            let (Some(s), s2) = (sibling("weight_scale"), sibling("weight_scale_2")) else {
                return Ok(None);
            };
            nvfp4_dequantize(w, s, s2, DType::F32).map(Some)
        }
        _ => Ok(None),
    }
}

/// Writes `out_dir` with every shard of `shards` merged under `adapter`, plus a regenerated
/// `model.safetensors.index.json` and the non-weight files of `src_dir`.
pub fn merge_out(
    src_dir: &Path,
    shards: &[PathBuf],
    adapter: &Adapter,
    out_dir: &Path,
    experts: Experts,
) -> Result<Report> {
    std::fs::create_dir_all(out_dir).map_err(hanzo_ml::Error::msg)?;
    let scale = adapter.spec.scale();
    let mut report = Report::default();
    let mut used = std::collections::BTreeSet::new();
    let mut weight_map = BTreeMap::new();
    for src in shards {
        let shard = hanzo_ml::safetensors::load(src, &Device::Cpu)?;
        let mut out: HashMap<String, Tensor> = HashMap::new();
        let mut pending: BTreeMap<String, Tensor> = BTreeMap::new();
        for (name, t) in &shard {
            let companion = COMPANIONS
                .iter()
                .find_map(|c| name.strip_suffix(&format!(".{c}")))
                .is_some_and(|p| {
                    shard
                        .get(&format!("{p}.weight"))
                        .is_some_and(|w| dequantize_possible(w, p, &shard))
                });
            let keep_input_scale = experts == Experts::Nvfp4
                && name.contains(".experts.")
                && name.ends_with(".input_scale");
            if companion && !keep_input_scale {
                continue;
            }
            if keep_input_scale {
                out.insert(name.clone(), t.clone());
                report.copied += 1;
                continue;
            }
            let dense = dequantize(name, &shard)?;
            let quantized = dense.is_some();
            let mut w = dense;
            if let Some((module, expert)) = module_of(name) {
                if let Some(f) = adapter.modules.get(&module) {
                    let base = match w.take() {
                        Some(d) => d,
                        None => t.to_dtype(DType::F32)?,
                    };
                    let delta = merged_delta(f, scale)?;
                    let delta = match expert {
                        Some(e) => delta.get(e)?,
                        None => delta,
                    };
                    if delta.dims() != base.dims() {
                        hanzo_ml::bail!(
                            "adapter delta {:?} does not fit {name} {:?}",
                            delta.dims(),
                            base.dims()
                        );
                    }
                    w = Some((base + delta)?);
                    used.insert(module);
                    report.merged += 1;
                }
            }
            match w {
                Some(w) => {
                    if quantized {
                        report.dequantized += 1;
                    }
                    if experts == Experts::Nvfp4 && quantized && name.contains(".experts.") {
                        pending
                            .insert(name.clone(), w.to_dtype(DType::BF16)?.to_dtype(DType::F32)?);
                    } else {
                        out.insert(name.clone(), w.to_dtype(DType::BF16)?);
                    }
                }
                None => {
                    report.copied += 1;
                    out.insert(name.clone(), t.clone());
                }
            }
        }
        report.requantized += requantize(&pending, &mut out)?;
        let file = src
            .file_name()
            .ok_or_else(|| hanzo_ml::Error::msg("shard has no file name"))?;
        for name in out.keys() {
            weight_map.insert(name.clone(), file.to_string_lossy().into_owned());
        }
        let dst = out_dir.join(file);
        hanzo_ml::safetensors::save(&out, &dst)?;
        report.shards.push(dst);
    }
    report.unmatched = adapter
        .modules
        .keys()
        .filter(|k| !used.contains(*k))
        .cloned()
        .collect();
    let index = serde_json::json!({"metadata": {}, "weight_map": weight_map});
    std::fs::write(
        out_dir.join("model.safetensors.index.json"),
        serde_json::to_vec_pretty(&index).map_err(hanzo_ml::Error::msg)?,
    )
    .map_err(hanzo_ml::Error::msg)?;
    for entry in std::fs::read_dir(src_dir).map_err(hanzo_ml::Error::msg)? {
        let path = entry.map_err(hanzo_ml::Error::msg)?.path();
        let name = path.file_name().map(|n| n.to_string_lossy().into_owned());
        let Some(name) = name else { continue };
        if !path.is_file()
            || name.ends_with(".safetensors")
            || name == "model.safetensors.index.json"
        {
            continue;
        }
        if name == "config.json" {
            // Nothing in the merged weights is quantized any more.
            let mut cfg: serde_json::Value =
                serde_json::from_slice(&std::fs::read(&path).map_err(hanzo_ml::Error::msg)?)
                    .map_err(hanzo_ml::Error::msg)?;
            if let Some(o) = cfg.as_object_mut() {
                o.remove("quantization_config");
                o.remove("quantization");
            }
            std::fs::write(
                out_dir.join(&name),
                serde_json::to_vec_pretty(&cfg).map_err(hanzo_ml::Error::msg)?,
            )
            .map_err(hanzo_ml::Error::msg)?;
        } else {
            std::fs::copy(&path, out_dir.join(&name)).map_err(hanzo_ml::Error::msg)?;
        }
    }
    Ok(report)
}

fn dequantize_possible(w: &Tensor, prefix: &str, shard: &HashMap<String, Tensor>) -> bool {
    match w.dtype() {
        DType::F8E4M3 => shard.contains_key(&format!("{prefix}.weight_scale_inv")),
        DType::U8 => shard.contains_key(&format!("{prefix}.weight_scale")),
        _ => false,
    }
}

/// ModelOpt's global scale: the largest block scale (E4M3 max 448) times the largest code (6).
const NVFP4_GLOBAL_DIVISOR: f32 = 6.0 * 448.0;

/// Quantizes each expert's merged projections into `out`; gate and up of one expert share a global.
fn requantize(
    pending: &BTreeMap<String, Tensor>,
    out: &mut HashMap<String, Tensor>,
) -> Result<usize> {
    use hanzo_quant::modelopt::block::quantize_nvfp4;
    let mut amax: BTreeMap<String, f32> = BTreeMap::new();
    let group = |name: &str| -> String {
        let p = name.strip_suffix(".weight").unwrap_or(name);
        let (head, proj) = p.rsplit_once('.').unwrap_or((p, ""));
        match proj {
            "gate_proj" | "up_proj" => format!("{head}.gate_up"),
            _ => p.to_string(),
        }
    };
    for (name, w) in pending {
        let m = w.abs()?.max_all()?.to_scalar::<f32>()?;
        let e = amax.entry(group(name)).or_insert(0.0);
        *e = e.max(m);
    }
    for (name, w) in pending {
        let (n, k) = w.dims2()?;
        let global = (amax[&group(name)] / NVFP4_GLOBAL_DIVISOR).max(f32::MIN_POSITIVE);
        let values = w.flatten_all()?.to_vec1::<f32>()?;
        let (mut codes, mut scales) = (Vec::new(), Vec::new());
        quantize_nvfp4(&values, global, &mut codes, &mut scales);
        let prefix = name.strip_suffix(".weight").unwrap_or(name);
        let dev = w.device();
        out.insert(name.clone(), Tensor::from_vec(codes, (n, k / 2), dev)?);
        let decoded: Vec<f32> = scales
            .iter()
            .map(|b| float8::F8E4M3::from_bits(*b).to_f32())
            .collect();
        out.insert(
            format!("{prefix}.weight_scale"),
            Tensor::from_vec(decoded, (n, k / 16), dev)?.to_dtype(DType::F8E4M3)?,
        );
        out.insert(
            format!("{prefix}.weight_scale_2"),
            Tensor::new(global, dev)?,
        );
    }
    Ok(pending.len())
}
