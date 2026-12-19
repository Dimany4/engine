//! BF16 checkpoint shard to ModelOpt checkpoint shard, one tensor at a time.
//!
//! The recipe is the one ModelOpt 0.48.0 PTQ of the base MoE applies:
//!
//! - routed experts `mlp.experts.{gate_up_proj [E,2I,H], down_proj [E,H,I]}` become per-expert
//!   `{gate,up,down}_proj.{weight, weight_scale, weight_scale_2, input_scale}` in NVFP4. Gate and up
//!   share one `weight_scale_2` (the amax over both). Their `input_scale`s are written apart, once
//!   calibrated (see [`write_input_scales`]).
//! - the n-gram table `ple.ple_embedding.ngram_embedding.shard_*.weight` becomes per-tensor E4M3
//!   under one F32 `weight_scale[1]` per layer, `amax / 448` over every shard of the table.
//! - every other tensor is copied byte for byte.
//!
//! Memory is bounded by one expert group or one table chunk, whatever the shard size.

use std::collections::{BTreeMap, HashSet};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use half::bf16;
use rayon::prelude::*;
use safetensors::tensor::{Dtype, SafeTensors, TensorView};
use serde::{Deserialize, Serialize};

use super::block::{fp8_scale, global_scale, quantize_fp8, quantize_nvfp4};
use crate::quantize::NVFP4_BLOCK;

const LAYERS: &str = "model.language_model.layers.";
const NGRAM: &str = ".ple.ple_embedding.ngram_embedding.shard_";
const EXPERT_GROUP: usize = 16;
const TABLE_CHUNK_ROWS: usize = 1 << 16;

/// The activation scales of the routed experts: `amax / (6 * 448)` of the layer's expert input
/// (shared by every expert's gate and up) and of the SwiGLU output (every expert's down), by layer.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct InputScales {
    pub gate_up: Vec<f32>,
    pub down: Vec<f32>,
}

impl InputScales {
    /// The scale of an activation whose largest magnitude is `amax`.
    pub fn from_amax(amax: f32) -> f32 {
        global_scale(amax)
    }

    pub fn read(path: &Path) -> Result<Self, Error> {
        Ok(serde_json::from_slice(&std::fs::read(path)?)?)
    }
}

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    #[error("json: {0}")]
    Json(#[from] serde_json::Error),
    #[error("safetensors: {0}")]
    Safetensors(#[from] safetensors::SafeTensorError),
    #[error("{0}")]
    Recipe(String),
}

fn recipe<T>(msg: String) -> Result<T, Error> {
    Err(Error::Recipe(msg))
}

/// What the recipe does with one source tensor.
enum Kind<'a> {
    GateUp { prefix: &'a str },
    Down { prefix: &'a str },
    Ngram { shard: usize },
    Copy,
}

fn kind(name: &str) -> Kind<'_> {
    let Some(rest) = name.strip_prefix(LAYERS) else {
        return Kind::Copy;
    };
    let Some((layer, tail)) = rest.split_once('.') else {
        return Kind::Copy;
    };
    if layer.parse::<usize>().is_err() {
        return Kind::Copy;
    }
    let prefix = &name[..name.len() - tail.len() - 1];
    match tail {
        "mlp.experts.gate_up_proj" => Kind::GateUp { prefix },
        "mlp.experts.down_proj" => Kind::Down { prefix },
        _ => match tail
            .strip_prefix(&NGRAM[1..])
            .and_then(|s| s.strip_suffix(".weight"))
            .and_then(|s| s.parse().ok())
        {
            Some(shard) => Kind::Ngram { shard },
            None => Kind::Copy,
        },
    }
}

struct Out {
    name: String,
    dtype: Dtype,
    shape: Vec<usize>,
}

fn out(name: String, dtype: Dtype, shape: &[usize]) -> Out {
    Out {
        name,
        dtype,
        shape: shape.to_vec(),
    }
}

fn bf16_view<'a>(t: &TensorView<'a>, name: &str, rank: usize) -> Result<&'a [u8], Error> {
    if t.dtype() != Dtype::BF16 || t.shape().len() != rank {
        return recipe(format!(
            "{name}: {:?} {:?}, want BF16 rank {rank}",
            t.dtype(),
            t.shape()
        ));
    }
    Ok(t.data())
}

fn to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(2)
        .map(|b| bf16::from_le_bytes([b[0], b[1]]).to_f32())
        .collect()
}

fn amax(bytes: &[u8]) -> f32 {
    bytes
        .par_chunks(1 << 20)
        .map(|c| {
            c.chunks_exact(2).fold(0f32, |a, b| {
                let v = bf16::from_le_bytes([b[0], b[1]]).to_f32().abs();
                if v.is_finite() {
                    a.max(v)
                } else {
                    f32::INFINITY
                }
            })
        })
        .reduce(|| 0.0, f32::max)
}

/// Largest magnitude of the n-gram tables in the shard at `src`.
pub fn table_amax(src: &Path) -> Result<f32, Error> {
    let map = unsafe { memmap2::Mmap::map(&File::open(src)?)? };
    let st = SafeTensors::deserialize(&map)?;
    let mut m = 0f32;
    for (name, t) in st.tensors() {
        if matches!(kind(&name), Kind::Ngram { .. }) {
            m = m.max(amax(bf16_view(&t, &name, 2)?));
        }
    }
    if !m.is_finite() {
        return recipe(format!(
            "{}: the n-gram table holds a non-finite value",
            src.display()
        ));
    }
    Ok(m)
}

/// A shard's header: names, dtypes and shapes in file order, with byte offsets from the data start.
fn header(outs: &[Out]) -> Result<(Vec<u8>, u64), Error> {
    let mut h = serde_json::Map::new();
    h.insert("__metadata__".into(), serde_json::json!({"format": "pt"}));
    let mut at = 0u64;
    for o in outs {
        let n = (o.shape.iter().product::<usize>() * o.dtype.bitsize() / 8) as u64;
        h.insert(
            o.name.clone(),
            serde_json::json!({"dtype": o.dtype, "shape": o.shape, "data_offsets": [at, at + n]}),
        );
        at += n;
    }
    let mut j = serde_json::to_vec(&h)?;
    while j.len() % 8 != 0 {
        j.push(b' ');
    }
    Ok((j, at))
}

/// Convert the BF16 shard `src` into `dst`. `table_scale` is the n-gram table's `weight_scale`
/// (see [`table_amax`]). Returns the written names.
pub fn convert_shard(
    src: &Path,
    dst: &Path,
    table_scale: Option<f32>,
) -> Result<Vec<String>, Error> {
    let map = unsafe { memmap2::Mmap::map(&File::open(src)?)? };
    let st = SafeTensors::deserialize(&map)?;
    let mut names: Vec<&str> = st.names();
    names.sort();

    // Plan: every output, in order, from the source headers alone.
    let mut plan: Vec<Out> = Vec::new();
    for name in &names {
        let t = st.tensor(name)?;
        let s = t.shape();
        match kind(name) {
            Kind::GateUp { prefix, .. } | Kind::Down { prefix, .. } => {
                let gate_up = matches!(kind(name), Kind::GateUp { .. });
                bf16_view(&t, name, 3)?;
                let (e, rows, cols) = (s[0], s[1], s[2]);
                if cols % NVFP4_BLOCK != 0 || (gate_up && rows % 2 != 0) {
                    return recipe(format!("{name}: shape {s:?} does not tile"));
                }
                let projs: &[&str] = if gate_up {
                    &["gate_proj", "up_proj"]
                } else {
                    &["down_proj"]
                };
                let rows = if gate_up { rows / 2 } else { rows };
                for x in 0..e {
                    for p in projs {
                        let b = format!("{prefix}.mlp.experts.{x}.{p}");
                        plan.push(out(format!("{b}.weight"), Dtype::U8, &[rows, cols / 2]));
                        plan.push(out(
                            format!("{b}.weight_scale"),
                            Dtype::F8_E4M3,
                            &[rows, cols / NVFP4_BLOCK],
                        ));
                        plan.push(out(format!("{b}.weight_scale_2"), Dtype::F32, &[]));
                    }
                }
            }
            Kind::Ngram { shard, .. } => {
                bf16_view(&t, name, 2)?;
                plan.push(out(name.to_string(), Dtype::F8_E4M3, s));
                if shard == 0 {
                    let table = name.rsplit_once(".shard_").unwrap().0;
                    plan.push(out(format!("{table}.weight_scale"), Dtype::F32, &[1]));
                }
            }
            Kind::Copy => plan.push(out(name.to_string(), t.dtype(), s)),
        }
    }
    // Verify strict 1-to-1 unique tensor names inside the planned shard before writing.
    let mut seen_plan: HashSet<&str> = HashSet::with_capacity(plan.len());
    for o in &plan {
        if !seen_plan.insert(o.name.as_str()) {
            return recipe(format!(
                "{}: duplicate output tensor `{}` in shard plan",
                dst.display(),
                o.name
            ));
        }
    }
    let (head, _) = header(&plan)?;

    let tmp = dst.with_extension("partial");
    let mut w = BufWriter::with_capacity(1 << 22, File::create(&tmp)?);
    w.write_all(&(head.len() as u64).to_le_bytes())?;
    w.write_all(&head)?;

    for name in &names {
        let t = st.tensor(name)?;
        let s = t.shape();
        match kind(name) {
            Kind::GateUp { .. } | Kind::Down { .. } => {
                let gate_up = matches!(kind(name), Kind::GateUp { .. });
                let (e, rows, cols) = (s[0], s[1], s[2]);
                let per = rows * cols * 2;
                let half = if gate_up { rows / 2 } else { rows };
                for g in (0..e).step_by(EXPERT_GROUP) {
                    let group: Vec<Vec<u8>> = (g..(g + EXPERT_GROUP).min(e))
                        .into_par_iter()
                        .map(|x| -> Result<Vec<u8>, Error> {
                            let v = to_f32(&t.data()[x * per..(x + 1) * per]);
                            if !v.iter().all(|y| y.is_finite()) {
                                return recipe(format!(
                                    "{name}: expert {x} holds a non-finite weight"
                                ));
                            }
                            let global = global_scale(v.iter().fold(0f32, |a, y| a.max(y.abs())));
                            let mut bytes = Vec::with_capacity(per / 3);
                            for part in v.chunks_exact(half * cols) {
                                let (mut c, mut sc) = (Vec::new(), Vec::new());
                                quantize_nvfp4(part, global, &mut c, &mut sc);
                                bytes.extend_from_slice(&c);
                                bytes.extend_from_slice(&sc);
                                bytes.extend_from_slice(&global.to_le_bytes());
                            }
                            Ok(bytes)
                        })
                        .collect::<Result<_, _>>()?;
                    for b in group {
                        w.write_all(&b)?;
                    }
                }
            }
            Kind::Ngram { shard, .. } => {
                let Some(scale) = table_scale else {
                    return recipe(format!("{name}: no table scale"));
                };
                let width = s[1] * 2;
                for rows in t.data().chunks(TABLE_CHUNK_ROWS * width) {
                    let q: Vec<u8> = rows
                        .par_chunks(width * 256)
                        .flat_map_iter(|c| {
                            let mut o = Vec::with_capacity(c.len() / 2);
                            quantize_fp8(&to_f32(c), scale, &mut o);
                            o
                        })
                        .collect();
                    w.write_all(&q)?;
                }
                if shard == 0 {
                    w.write_all(&scale.to_le_bytes())?;
                }
            }
            Kind::Copy => w.write_all(t.data())?,
        }
    }
    w.flush()?;
    drop(w);
    std::fs::rename(&tmp, dst)?;
    Ok(plan.into_iter().map(|o| o.name).collect())
}

/// `weight_scale` of the n-gram tables whose largest magnitude is `amax`.
pub fn table_scale(amax: f32) -> f32 {
    fp8_scale(amax)
}

/// Write `model.safetensors.index.json` for the shards in `dir` (every `*.safetensors`).
pub fn write_index(dir: &Path) -> Result<usize, Error> {
    let mut map: BTreeMap<String, String> = BTreeMap::new();
    let mut total = 0u64;
    let mut files: Vec<_> = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "safetensors"))
        .collect();
    files.sort();
    for f in files {
        let file = File::open(&f)?;
        let m = unsafe { memmap2::Mmap::map(&file)? };
        let Some(n) = m
            .get(..8)
            .map(|b| u64::from_le_bytes(b.try_into().unwrap()) as usize)
        else {
            return recipe(format!(
                "{}: shorter than a safetensors header",
                f.display()
            ));
        };
        let Some(head) = m.get(8..8usize.saturating_add(n)) else {
            return recipe(format!(
                "{}: header runs past the end of the file",
                f.display()
            ));
        };
        let h: serde_json::Map<String, serde_json::Value> = serde_json::from_slice(head)?;
        let base = f.file_name().unwrap().to_string_lossy().into_owned();
        for (k, v) in h {
            if k == "__metadata__" {
                continue;
            }
            if map.insert(k.clone(), base.clone()).is_some() {
                return recipe(format!("{k} is in two shards"));
            }
            let o = &v["data_offsets"];
            total += o[1].as_u64().unwrap_or(0) - o[0].as_u64().unwrap_or(0);
        }
    }
    let n = map.len();
    std::fs::write(
        dir.join("model.safetensors.index.json"),
        serde_json::to_vec_pretty(
            &serde_json::json!({"metadata": {"total_size": total}, "weight_map": map}),
        )?,
    )?;
    verify_index_uniqueness(dir)?;
    Ok(n)
}

/// Post-write validator asserting strict 1-to-1 uniqueness across all shards and `weight_map`:
/// `all_shard_keys.len() == unique_shard_keys.len() == weight_map.len()`.
pub fn verify_index_uniqueness(dir: &Path) -> Result<usize, Error> {
    let idx: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("model.safetensors.index.json"))?)?;
    let weight_map = idx["weight_map"]
        .as_object()
        .ok_or_else(|| Error::Recipe("model.safetensors.index.json missing weight_map".into()))?;
    let mut all_shard_keys: Vec<String> = Vec::new();
    let mut unique_shard_keys: HashSet<String> = HashSet::new();
    let mut files: Vec<_> = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.extension().is_some_and(|x| x == "safetensors")
                && p.file_name().and_then(|n| n.to_str()) != Some("zen7_loop_weights.safetensors")
        })
        .collect();
    files.sort();
    for f in files {
        let base = f.file_name().unwrap().to_string_lossy().into_owned();
        let file = File::open(&f)?;
        let m = unsafe { memmap2::Mmap::map(&file)? };
        let Some(n) = m
            .get(..8)
            .map(|b| u64::from_le_bytes(b.try_into().unwrap()) as usize)
        else {
            return recipe(format!(
                "{}: shorter than a safetensors header",
                f.display()
            ));
        };
        let Some(head) = m.get(8..8usize.saturating_add(n)) else {
            return recipe(format!(
                "{}: header runs past the end of the file",
                f.display()
            ));
        };
        let h: serde_json::Map<String, serde_json::Value> = serde_json::from_slice(head)?;
        for k in h.keys() {
            if k == "__metadata__" {
                continue;
            }
            all_shard_keys.push(k.clone());
            if !unique_shard_keys.insert(k.clone()) {
                return recipe(format!(
                    "duplicate tensor `{k}` across shards (also in `{base}`)"
                ));
            }
            match weight_map.get(k).and_then(|v| v.as_str()) {
                Some(owner) if owner == base => {}
                other => {
                    return recipe(format!(
                        "tensor `{k}` in `{base}` does not match weight_map owner `{other:?}`"
                    ));
                }
            }
        }
    }
    if all_shard_keys.len() != unique_shard_keys.len()
        || unique_shard_keys.len() != weight_map.len()
    {
        return recipe(format!(
            "safetensors index uniqueness check failed: all_shard_keys={}, unique={}, weight_map={}",
            all_shard_keys.len(),
            unique_shard_keys.len(),
            weight_map.len()
        ));
    }
    Ok(weight_map.len())
}

/// Write `model-input-scales.safetensors` beside the quantized shards of `dir`: for every expert
/// projection with a `weight_scale_2` in the index, its layer's `input_scale`.
pub fn write_input_scales(dir: &Path, scales: &InputScales) -> Result<usize, Error> {
    let idx: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("model.safetensors.index.json"))?)?;
    let mut names: Vec<(String, f32)> = Vec::new();
    for name in idx["weight_map"]
        .as_object()
        .into_iter()
        .flatten()
        .map(|(k, _)| k)
    {
        let Some(base) = name.strip_suffix(".weight_scale_2") else {
            continue;
        };
        let Some(rest) = base.strip_prefix(LAYERS) else {
            continue;
        };
        let (layer, tail) = rest.split_once('.').unwrap_or_default();
        let (Ok(layer), Some(proj)) = (layer.parse::<usize>(), tail.rsplit('.').next()) else {
            continue;
        };
        if !tail.starts_with("mlp.experts.") {
            continue;
        }
        let v = if proj == "down_proj" {
            &scales.down
        } else {
            &scales.gate_up
        };
        let Some(s) = v.get(layer) else {
            return recipe(format!("no activation scale for layer {layer}"));
        };
        names.push((format!("{base}.input_scale"), *s));
    }
    names.sort_by(|a, b| a.0.cmp(&b.0));
    let plan: Vec<Out> = names
        .iter()
        .map(|(n, _)| out(n.clone(), Dtype::F32, &[]))
        .collect();
    // Verify strict 1-to-1 unique tensor names inside the planned shard before writing.
    let mut seen_plan: HashSet<&str> = HashSet::with_capacity(plan.len());
    for o in &plan {
        if !seen_plan.insert(o.name.as_str()) {
            return recipe(format!(
                "{}: duplicate output tensor `{}` in input-scales plan",
                dir.display(),
                o.name
            ));
        }
    }
    let (head, _) = header(&plan)?;
    let mut w = BufWriter::new(File::create(dir.join("model-input-scales.safetensors"))?);
    w.write_all(&(head.len() as u64).to_le_bytes())?;
    w.write_all(&head)?;
    for (_, s) in &names {
        w.write_all(&s.to_le_bytes())?;
    }
    w.flush()?;
    drop(w);
    write_index(dir)?;
    Ok(names.len())
}
