//! Agreement of the native quantizer with another ModelOpt checkpoint of the same BF16 source.

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

use half::bf16;
use safetensors::tensor::{Dtype, SafeTensors};
use serde::Serialize;

use super::block::{dequantize_nvfp4, fp8_scale, global_scale, quantize_fp8, quantize_nvfp4};
use super::convert::Error;

/// Counts and errors over the compared expert projections.
#[derive(Debug, Default, Serialize)]
pub struct Report {
    pub projections: usize,
    pub weight_scale_2_equal: usize,
    pub scale_bytes: usize,
    pub scale_bytes_equal: usize,
    pub code_bytes: usize,
    pub code_bytes_equal: usize,
    /// Largest `|ours - theirs|` of the dequantized values, over every element compared.
    pub max_dequant_diff: f32,
    /// Root mean square error of each against the BF16 source.
    pub rmse_ours: f64,
    pub rmse_theirs: f64,
    pub elements: usize,
}

struct Reference {
    map: HashMap<String, String>,
    dir: std::path::PathBuf,
    open: HashMap<String, memmap2::Mmap>,
}

impl Reference {
    fn new(dir: &Path) -> Result<Self, Error> {
        let idx: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("model.safetensors.index.json"))?)?;
        let map = serde_json::from_value(idx["weight_map"].clone())?;
        Ok(Self {
            map,
            dir: dir.into(),
            open: HashMap::new(),
        })
    }

    fn get(&mut self, name: &str) -> Result<(Dtype, Vec<u8>), Error> {
        let Some(file) = self.map.get(name).cloned() else {
            return Err(Error::Recipe(format!("{name} is not in the reference")));
        };
        if !self.open.contains_key(&file) {
            let m = unsafe { memmap2::Mmap::map(&File::open(self.dir.join(&file))?)? };
            self.open.insert(file.clone(), m);
        }
        let st = SafeTensors::deserialize(&self.open[&file])?;
        let t = st.tensor(name)?;
        Ok((t.dtype(), t.data().to_vec()))
    }

    fn scalar(&mut self, name: &str) -> Result<f32, Error> {
        let (_, d) = self.get(name)?;
        Ok(f32::from_le_bytes(d[..4].try_into().unwrap()))
    }
}

/// Quantize experts `experts` of the fused BF16 tensor `name` (`...mlp.experts.gate_up_proj` or
/// `...down_proj`) in `bf16_shard` and compare against `reference` (a ModelOpt checkpoint dir).
pub fn expert_parity(
    bf16_shard: &Path,
    name: &str,
    reference: &Path,
    experts: &[usize],
) -> Result<Report, Error> {
    let map = unsafe { memmap2::Mmap::map(&File::open(bf16_shard)?)? };
    let st = SafeTensors::deserialize(&map)?;
    let t = st.tensor(name)?;
    let (prefix, tail) = name.rsplit_once(".mlp.experts.").unwrap();
    let s = t.shape();
    let (rows, cols) = (s[1], s[2]);
    let gate_up = tail == "gate_up_proj";
    let half = if gate_up { rows / 2 } else { rows };
    let projs: &[&str] = if gate_up {
        &["gate_proj", "up_proj"]
    } else {
        &["down_proj"]
    };
    let mut r = Reference::new(reference)?;
    let mut rep = Report::default();
    let (mut se_ours, mut se_theirs) = (0f64, 0f64);
    for &e in experts {
        let v: Vec<f32> = t.data()[e * rows * cols * 2..(e + 1) * rows * cols * 2]
            .chunks_exact(2)
            .map(|b| bf16::from_le_bytes([b[0], b[1]]).to_f32())
            .collect();
        let global = global_scale(v.iter().fold(0f32, |a, x| a.max(x.abs())));
        for (i, p) in projs.iter().enumerate() {
            let w = &v[i * half * cols..(i + 1) * half * cols];
            let base = format!("{prefix}.mlp.experts.{e}.{p}");
            let (mut c, mut sc) = (vec![], vec![]);
            quantize_nvfp4(w, global, &mut c, &mut sc);
            let theirs_g = r.scalar(&format!("{base}.weight_scale_2"))?;
            let (_, tc) = r.get(&format!("{base}.weight"))?;
            let (_, ts) = r.get(&format!("{base}.weight_scale"))?;
            rep.projections += 1;
            rep.weight_scale_2_equal += (theirs_g.to_bits() == global.to_bits()) as usize;
            rep.scale_bytes += sc.len();
            rep.scale_bytes_equal += sc.iter().zip(&ts).filter(|(a, b)| a == b).count();
            rep.code_bytes += c.len();
            rep.code_bytes_equal += c.iter().zip(&tc).filter(|(a, b)| a == b).count();
            let ours = dequantize_nvfp4(&c, &sc, global);
            let theirs = dequantize_nvfp4(&tc, &ts, theirs_g);
            for ((o, t2), x) in ours.iter().zip(&theirs).zip(w) {
                rep.max_dequant_diff = rep.max_dequant_diff.max((o - t2).abs());
                se_ours += ((o - x) as f64).powi(2);
                se_theirs += ((t2 - x) as f64).powi(2);
            }
            rep.elements += w.len();
        }
    }
    rep.rmse_ours = (se_ours / rep.elements as f64).sqrt();
    rep.rmse_theirs = (se_theirs / rep.elements as f64).sqrt();
    Ok(rep)
}

/// The n-gram table comparison: the scale and the bytes.
#[derive(Debug, Default, Serialize)]
pub struct TableReport {
    pub scale_ours: f32,
    pub scale_theirs: f32,
    pub bytes: usize,
    pub bytes_equal: usize,
    /// Largest `|ours - theirs|` after dequantizing each with its own scale.
    pub max_dequant_diff: f32,
}

/// Quantize the BF16 table tensor `name` of `bf16_shard` with `amax` (over the whole table) and
/// compare with the same tensor and `weight_scale` of `reference`.
pub fn table_parity(
    bf16_shard: &Path,
    name: &str,
    reference: &Path,
    amax: f32,
) -> Result<TableReport, Error> {
    let map = unsafe { memmap2::Mmap::map(&File::open(bf16_shard)?)? };
    let st = SafeTensors::deserialize(&map)?;
    let v: Vec<f32> = st
        .tensor(name)?
        .data()
        .chunks_exact(2)
        .map(|b| bf16::from_le_bytes([b[0], b[1]]).to_f32())
        .collect();
    let scale = fp8_scale(amax);
    let mut q = Vec::with_capacity(v.len());
    quantize_fp8(&v, scale, &mut q);
    let mut r = Reference::new(reference)?;
    let (_, theirs) = r.get(name)?;
    let table = name.rsplit_once(".shard_").unwrap().0;
    let theirs_scale = r.scalar(&format!("{table}.weight_scale"))?;
    let mut rep = TableReport {
        scale_ours: scale,
        scale_theirs: theirs_scale,
        bytes: q.len(),
        ..Default::default()
    };
    for (a, b) in q.iter().zip(&theirs) {
        rep.bytes_equal += (a == b) as usize;
        let d = (float8::F8E4M3::from_bits(*a).to_f32() * scale
            - float8::F8E4M3::from_bits(*b).to_f32() * theirs_scale)
            .abs();
        rep.max_dequant_diff = rep.max_dequant_diff.max(d);
    }
    Ok(rep)
}
