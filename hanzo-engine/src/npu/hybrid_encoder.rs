//! XLM-RoBERTa encoder that runs on the host except for its weight
//! multiplications, which a [`Projector`] does.
//!
//! Every weight multiplication is independent per token, so the real tokens of
//! a batch are packed into one matrix and padding costs nothing. Attention runs
//! per sequence over those rows.

use std::path::Path;

use anyhow::{anyhow, Context, Result};
use gemm::{gemm, Parallelism};
#[inline]
fn exp_in_place(xs: &mut [f32]) {
    for x in xs {
        *x = x.exp();
    }
}

/// Exact f32 GeLU (`0.5 * x * (1 + erf(x / sqrt(2)))`) using Abramowitz-Stegun 7.1.26
/// evaluated in f64 (max error < 1.5e-7, well below f32 ULP tolerance).
#[inline]
fn gelu_erf(input: &[f32], output: &mut [f32]) {
    const INV_SQRT_2: f64 = std::f64::consts::FRAC_1_SQRT_2;
    for (&x, y) in input.iter().zip(output.iter_mut()) {
        let xf = f64::from(x);
        let z = (xf * INV_SQRT_2).abs();
        let t = 1.0 / (1.0 + 0.3275911 * z);
        let poly = t
            * (0.254829592
                + t * (-0.284496736
                    + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
        let erf_abs = 1.0 - poly * (-z * z).exp();
        let erf_val = if xf < 0.0 { -erf_abs } else { erf_abs };
        *y = (0.5 * xf * (1.0 + erf_val)) as f32;
    }
}
use hanzo_ml::{DType, Device, Tensor};
use rayon::prelude::*;
use serde::Deserialize;

/// Query rows of one attention task.
const QUERY_ROWS: usize = 32;

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct EncoderConfig {
    pub model_type: String,
    pub hidden_act: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub intermediate_size: usize,
    pub max_position_embeddings: usize,
    pub layer_norm_eps: f32,
    pub pad_token_id: usize,
}

impl EncoderConfig {
    pub(crate) fn read(path: &Path) -> Result<Self> {
        let raw =
            std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        let config: Self = serde_json::from_str(&raw)
            .with_context(|| format!("{} is not an encoder config", path.display()))?;
        if config.model_type != "xlm-roberta" || config.hidden_act != "gelu" {
            anyhow::bail!(
                "the hybrid encoder runs xlm-roberta with gelu, not {} with {}",
                config.model_type,
                config.hidden_act
            );
        }
        let heads = config.num_attention_heads;
        if heads == 0 || config.hidden_size == 0 || !config.hidden_size.is_multiple_of(heads) {
            anyhow::bail!(
                "hidden size {} does not split into {heads} heads",
                config.hidden_size
            );
        }
        Ok(config)
    }
}

/// The weight multiplications of one layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Projection {
    /// Query, key and value side by side.
    Qkv,
    Output,
    Up,
    Down,
}

impl Projection {
    pub(crate) const ALL: [Self; 4] = [Self::Qkv, Self::Output, Self::Up, Self::Down];

    /// Input and output width.
    pub(crate) fn dims(self, config: &EncoderConfig) -> (usize, usize) {
        let (h, f) = (config.hidden_size, config.intermediate_size);
        match self {
            Self::Qkv => (h, 3 * h),
            Self::Output => (h, h),
            Self::Up => (h, f),
            Self::Down => (f, h),
        }
    }
}

/// Multiplies packed token rows by the weights of a layer.
pub(crate) trait Projector: Send {
    /// Take one weight, row-major `[inner, cols]`. Called once per projection,
    /// layer by layer, in the order of [`Projection::ALL`].
    fn add_weight(&mut self, which: Projection, weight: Vec<f32>) -> Result<()>;

    /// `out = x * weight` for row-major `x: [rows, inner]`, `out: [rows, cols]`.
    fn project(
        &mut self,
        layer: usize,
        which: Projection,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<()>;
}

/// The same multiplications in f32 on the CPU.
pub(crate) struct CpuProjector {
    weights: Vec<Vec<f32>>,
    config: EncoderConfig,
}

impl CpuProjector {
    pub(crate) fn new(config: EncoderConfig) -> Self {
        Self {
            weights: Vec::new(),
            config,
        }
    }
}

impl Projector for CpuProjector {
    fn add_weight(&mut self, _which: Projection, weight: Vec<f32>) -> Result<()> {
        self.weights.push(weight);
        Ok(())
    }

    fn project(
        &mut self,
        layer: usize,
        which: Projection,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<()> {
        let (inner, cols) = which.dims(&self.config);
        let weight = self
            .weights
            .get(layer * Projection::ALL.len() + which as usize)
            .ok_or_else(|| anyhow!("no weight for layer {layer} {which:?}"))?;
        multiply(x, weight, out, inner, cols, Parallelism::Rayon(0));
        Ok(())
    }
}

/// `out = x * weight`, all row-major.
pub(crate) fn multiply(
    x: &[f32],
    weight: &[f32],
    out: &mut [f32],
    inner: usize,
    cols: usize,
    parallelism: Parallelism,
) {
    let rows = x.len() / inner;
    assert_eq!(x.len(), rows * inner);
    assert_eq!(weight.len(), inner * cols);
    assert_eq!(out.len(), rows * cols);
    // SAFETY: the lengths match the shapes and strides, and `out` is exclusive.
    unsafe {
        gemm(
            rows,
            cols,
            inner,
            out.as_mut_ptr(),
            1,
            cols as isize,
            false,
            x.as_ptr(),
            1,
            inner as isize,
            weight.as_ptr(),
            1,
            cols as isize,
            0.,
            1.,
            false,
            false,
            false,
            parallelism,
        );
    }
}

struct Norm {
    weight: Vec<f32>,
    bias: Vec<f32>,
}

impl Norm {
    /// `x = norm(x + y)` over rows.
    fn add_norm(&self, x: &mut [f32], y: &[f32], eps: f32) {
        let width = self.weight.len();
        x.par_chunks_mut(width)
            .zip(y.par_chunks(width))
            .for_each(|(x, y)| {
                for (x, y) in x.iter_mut().zip(y) {
                    *x += y;
                }
                self.row(x, eps);
            });
    }

    fn row(&self, x: &mut [f32], eps: f32) {
        let scale = 1. / x.len() as f32;
        let mean = lane_sum(x, |v| v) * scale;
        let var = lane_sum(x, |v| (v - mean) * (v - mean)) * scale;
        let inv = 1. / (var + eps).sqrt();
        for ((x, w), b) in x.iter_mut().zip(&self.weight).zip(&self.bias) {
            *x = (*x - mean) * inv * w + b;
        }
    }
}

/// Sum of `f` over `xs` in independent lanes, which the compiler vectorizes.
fn lane_sum(xs: &[f32], f: impl Fn(f32) -> f32) -> f32 {
    const LANES: usize = 16;
    let mut sum = [0f32; LANES];
    let chunks = xs.chunks_exact(LANES);
    let rest: f32 = chunks.remainder().iter().map(|&x| f(x)).sum();
    for chunk in chunks {
        for (s, &x) in sum.iter_mut().zip(chunk) {
            *s += f(x);
        }
    }
    sum.iter().sum::<f32>() + rest
}

struct Layer {
    /// By [`Projection`].
    bias: [Vec<f32>; 4],
    attention_norm: Norm,
    output_norm: Norm,
}

pub(crate) struct HybridEncoder {
    config: EncoderConfig,
    words: Vec<f32>,
    /// Position rows with the token-type row already added.
    positions: Vec<f32>,
    norm: Norm,
    layers: Vec<Layer>,
    projector: Box<dyn Projector>,
}

/// The checkpoint of a model directory: `model.safetensors`, or the original
/// `pytorch_model.bin`.
enum Checkpoint {
    Safe(hanzo_ml::safetensors::MmapedSafetensors),
    Pickle(hanzo_ml::pickle::PthTensors),
}

impl Checkpoint {
    fn open(dir: &Path) -> Result<Self> {
        let safe = dir.join("model.safetensors");
        if safe.exists() {
            // SAFETY: the file is only read, and not modified while it is mapped.
            return Ok(Self::Safe(unsafe {
                hanzo_ml::safetensors::MmapedSafetensors::new(&safe)?
            }));
        }
        let bin = dir.join("pytorch_model.bin");
        if bin.exists() {
            return Ok(Self::Pickle(hanzo_ml::pickle::PthTensors::new(&bin, None)?));
        }
        anyhow::bail!(
            "no model.safetensors or pytorch_model.bin in {}",
            dir.display()
        )
    }

    fn tensor(&self, name: &str, shape: &[usize]) -> Result<Tensor> {
        let tensor = match self {
            Self::Safe(st) => st
                .load(name, &Device::Cpu)
                .with_context(|| format!("loading {name}"))?,
            Self::Pickle(pth) => pth
                .get(name)?
                .ok_or_else(|| anyhow!("the checkpoint has no {name}"))?,
        };
        if tensor.dims() != shape {
            anyhow::bail!("{name} is {:?}, expected {shape:?}", tensor.dims());
        }
        Ok(tensor.to_dtype(DType::F32)?)
    }

    fn values(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        Ok(self.tensor(name, shape)?.flatten_all()?.to_vec1()?)
    }
}

impl HybridEncoder {
    pub(crate) fn load(
        dir: &Path,
        config: EncoderConfig,
        mut projector: Box<dyn Projector>,
    ) -> Result<Self> {
        let ck = Checkpoint::open(dir)?;
        let h = config.hidden_size;
        let norm = |name: &str| -> Result<Norm> {
            Ok(Norm {
                weight: ck.values(&format!("{name}.weight"), &[h])?,
                bias: ck.values(&format!("{name}.bias"), &[h])?,
            })
        };
        let words = ck.values("embeddings.word_embeddings.weight", &[config.vocab_size, h])?;
        let mut positions = ck.values(
            "embeddings.position_embeddings.weight",
            &[config.max_position_embeddings, h],
        )?;
        let kind = ck.values("embeddings.token_type_embeddings.weight", &[1, h])?;
        for row in positions.chunks_exact_mut(h) {
            for (x, k) in row.iter_mut().zip(&kind) {
                *x += k;
            }
        }
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            let at = |name: &str| format!("encoder.layer.{i}.{name}");
            let mut bias: [Vec<f32>; 4] = Default::default();
            for which in Projection::ALL {
                let (inner, cols) = which.dims(&config);
                let names: &[&str] = match which {
                    Projection::Qkv => &[
                        "attention.self.query",
                        "attention.self.key",
                        "attention.self.value",
                    ],
                    Projection::Output => &["attention.output.dense"],
                    Projection::Up => &["intermediate.dense"],
                    Projection::Down => &["output.dense"],
                };
                let each = cols / names.len();
                let mut weights = Vec::with_capacity(names.len());
                for name in names {
                    // Stored `[cols, inner]`; the multiplication wants it transposed.
                    let weight = ck.tensor(&at(&format!("{name}.weight")), &[each, inner])?;
                    weights.push(weight.t()?);
                    bias[which as usize].extend(ck.values(&at(&format!("{name}.bias")), &[each])?);
                }
                let weight = Tensor::cat(&weights, 1)?.flatten_all()?.to_vec1()?;
                projector.add_weight(which, weight)?;
            }
            layers.push(Layer {
                bias,
                attention_norm: norm(&at("attention.output.LayerNorm"))?,
                output_norm: norm(&at("output.LayerNorm"))?,
            });
        }
        Ok(Self {
            norm: norm("embeddings.LayerNorm")?,
            words,
            positions,
            layers,
            projector,
            config,
        })
    }

    /// Encode sequences of token ids and return each one's first hidden state,
    /// `[sequences, hidden]`.
    pub(crate) fn first_states(&mut self, sequences: &[Vec<u32>]) -> Result<Vec<f32>> {
        let h = self.config.hidden_size;
        let eps = self.config.layer_norm_eps;
        let first = self.config.pad_token_id + 1;
        let tokens: usize = sequences.iter().map(Vec::len).sum();
        let mut x = Vec::with_capacity(tokens * h);
        for ids in sequences {
            if ids.is_empty() {
                anyhow::bail!("a sequence has no tokens");
            }
            for (i, &id) in ids.iter().enumerate() {
                let word = row(&self.words, id as usize, h)
                    .ok_or_else(|| anyhow!("token id {id} is outside the vocabulary"))?;
                let position = row(&self.positions, first + i, h)
                    .ok_or_else(|| anyhow!("{} tokens exceed the model's positions", ids.len()))?;
                x.extend(word.iter().zip(position).map(|(w, p)| w + p));
            }
        }
        x.par_chunks_mut(h).for_each(|r| self.norm.row(r, eps));

        let lengths: Vec<usize> = sequences.iter().map(Vec::len).collect();
        let mut qkv = vec![0f32; tokens * 3 * h];
        let mut y = vec![0f32; tokens * h];
        let mut up = vec![0f32; tokens * self.config.intermediate_size];
        let mut act = vec![0f32; up.len()];
        for (i, layer) in self.layers.iter().enumerate() {
            let mut project = |which: Projection, x: &[f32], out: &mut [f32]| -> Result<()> {
                self.projector.project(i, which, x, out)?;
                add_bias(out, &layer.bias[which as usize]);
                Ok(())
            };
            project(Projection::Qkv, &x, &mut qkv)?;
            attend(&qkv, &mut y, &lengths, h, self.config.num_attention_heads);
            // `act` is scratch here; it holds at least one hidden row per token.
            let out = act
                .get_mut(..tokens * h)
                .ok_or_else(|| anyhow!("intermediate size is below the hidden size"))?;
            project(Projection::Output, &y, out)?;
            layer.attention_norm.add_norm(&mut x, out, eps);
            project(Projection::Up, &x, &mut up)?;
            let width = self.config.intermediate_size;
            act.par_chunks_mut(width)
                .zip(up.par_chunks(width))
                .for_each(|(out, x)| gelu_erf(x, out));
            project(Projection::Down, &act, &mut y)?;
            layer.output_norm.add_norm(&mut x, &y, eps);
        }

        let mut out = Vec::with_capacity(sequences.len() * h);
        let mut start = 0;
        for len in lengths {
            out.extend_from_slice(&x[start * h..(start + 1) * h]);
            start += len;
        }
        Ok(out)
    }
}

fn row(table: &[f32], index: usize, width: usize) -> Option<&[f32]> {
    let start = index.checked_mul(width)?;
    table.get(start..start.checked_add(width)?)
}

fn add_bias(rows: &mut [f32], bias: &[f32]) {
    rows.par_chunks_mut(bias.len()).for_each(|row| {
        for (x, b) in row.iter_mut().zip(bias) {
            *x += b;
        }
    });
}

/// Self-attention of packed sequences: `qkv: [tokens, 3 * hidden]` to
/// `out: [tokens, hidden]`.
fn attend(qkv: &[f32], out: &mut [f32], lengths: &[usize], hidden: usize, heads: usize) {
    let mut tasks = Vec::new();
    let (mut rest, mut start) = (out, 0);
    for &len in lengths {
        let (own, tail) = rest.split_at_mut(len * hidden);
        rest = tail;
        for (tile, dst) in own.chunks_mut(QUERY_ROWS * hidden).enumerate() {
            tasks.push((start, len, tile * QUERY_ROWS, dst));
        }
        start += len;
    }
    let dim = hidden / heads;
    let stride = 3 * hidden;
    let scale = 1. / (dim as f32).sqrt();
    tasks
        .into_par_iter()
        .for_each_init(Vec::new, |scores, (start, len, first, dst)| {
            let rows = dst.len() / hidden;
            let sequence = &qkv[start * stride..(start + len) * stride];
            scores.clear();
            scores.resize(rows * len, 0f32);
            for head in 0..heads {
                let q = &sequence[first * stride + head * dim..];
                let k = &sequence[hidden + head * dim..];
                let v = &sequence[2 * hidden + head * dim..];
                let dst = &mut dst[head * dim..];
                // The last row reads `dim` values from its offset.
                assert!(q.len() >= (rows - 1) * stride + dim);
                assert!(k.len() >= (len - 1) * stride + dim);
                assert!(v.len() >= (len - 1) * stride + dim);
                assert!(dst.len() >= (rows - 1) * hidden + dim);
                // SAFETY: the assertions above bound every strided access, and
                // `scores` and `dst` belong to this task alone.
                unsafe {
                    gemm(
                        rows,
                        len,
                        dim,
                        scores.as_mut_ptr(),
                        1,
                        len as isize,
                        false,
                        q.as_ptr(),
                        1,
                        stride as isize,
                        k.as_ptr(),
                        stride as isize,
                        1,
                        0.,
                        scale,
                        false,
                        false,
                        false,
                        Parallelism::None,
                    );
                }
                for row in scores.chunks_exact_mut(len) {
                    softmax(row);
                }
                // SAFETY: as above.
                unsafe {
                    gemm(
                        rows,
                        dim,
                        len,
                        dst.as_mut_ptr(),
                        1,
                        hidden as isize,
                        false,
                        scores.as_ptr(),
                        1,
                        len as isize,
                        v.as_ptr(),
                        1,
                        stride as isize,
                        0.,
                        1.,
                        false,
                        false,
                        false,
                        Parallelism::None,
                    );
                }
            }
        });
}

fn softmax(row: &mut [f32]) {
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    for x in row.iter_mut() {
        *x -= max;
    }
    exp_in_place(row);
    let inv = lane_sum(row, |x| x).recip();
    for x in row {
        *x *= inv;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attention_of_packed_sequences_matches_each_alone() {
        let (hidden, heads) = (8, 2);
        let lengths = [QUERY_ROWS + 3, 1, 5];
        let tokens: usize = lengths.iter().sum();
        let qkv: Vec<f32> = (0..tokens * 3 * hidden)
            .map(|i| ((i * 37 % 101) as f32) / 50. - 1.)
            .collect();
        let mut packed = vec![0f32; tokens * hidden];
        attend(&qkv, &mut packed, &lengths, hidden, heads);

        let dim = hidden / heads;
        let mut start = 0;
        for len in lengths {
            let at = |t: usize, part: usize, head: usize, d: usize| {
                qkv[(start + t) * 3 * hidden + part * hidden + head * dim + d]
            };
            for t in 0..len {
                for head in 0..heads {
                    let scores: Vec<f32> = (0..len)
                        .map(|s| {
                            let dot: f32 = (0..dim)
                                .map(|d| at(t, 0, head, d) * at(s, 1, head, d))
                                .sum();
                            (dot / (dim as f32).sqrt()).exp()
                        })
                        .collect();
                    let total: f32 = scores.iter().sum();
                    for d in 0..dim {
                        let want: f32 = (0..len)
                            .map(|s| scores[s] / total * at(s, 2, head, d))
                            .sum();
                        let got = packed[(start + t) * hidden + head * dim + d];
                        assert!((want - got).abs() < 1e-5, "{want} {got}");
                    }
                }
            }
            start += len;
        }
    }

    #[test]
    fn norm_centers_and_scales() {
        let norm = Norm {
            weight: vec![2.; 20],
            bias: vec![1.; 20],
        };
        let mut x: Vec<f32> = (0..20).map(|i| i as f32).collect();
        norm.row(&mut x, 0.);
        let mean = x.iter().sum::<f32>() / 20.;
        let var = x.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / 20.;
        assert!((mean - 1.).abs() < 1e-5 && (var - 4.).abs() < 1e-4);
    }
}
