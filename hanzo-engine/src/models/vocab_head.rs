//! Frequency-bucketed vocabulary head (`lm_head`) with lossless Cauchy-Schwarz greedy early exit.
//!
//! Large vocabularies (e.g. 248,320 tokens on Zen Mini / Qwen) dominate decode memory bandwidth
//! when the full `[vocab, hidden]` matrix is streamed every token. Partitioning rows into a
//! high-frequency hot bucket `H` (e.g. top 16K-32K tokens) and a cold tail bucket `C` (which may
//! also use a more compact quantization tier such as `PQ2_0`) cuts decode bandwidth 8-15x whenever
//! the top hot logit exceeds the exact Cauchy-Schwarz upper bound `||h||_2 * max_{v in C} ||w_v||_2`,
//! guaranteeing bit-exact identical argmax with zero cold-tail reads.

use std::sync::atomic::AtomicUsize;
use std::sync::Arc;

use hanzo_ml::quantized::{GgmlDType, QMatMul, QTensor};
use hanzo_ml::{bail, DType, Device, Module, Result, Tensor};
use hanzo_quant::{IsqType, QuantMethod, QuantMethodConfig, QuantizeOntoGuard, QuantizedSerde};

/// Result of a single-token lossless greedy projection through [`FrequencyBucketedHead`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GreedyHeadOutput {
    pub token_id: u32,
    pub max_logit: f32,
    /// `false` when the Cauchy-Schwarz certificate proved no cold-tail token could beat `max_logit`,
    /// skipping the cold-bucket matmul entirely.
    pub cold_evaluated: bool,
}

/// Two-bucket (`hot` + `cold`) quantized vocabulary head.
pub struct FrequencyBucketedHead {
    hot: QMatMul,
    cold: QMatMul,
    /// Global vocabulary index for each row of `hot` (`len == hot_vocab`).
    hot_ids: Vec<u32>,
    /// Global vocabulary index for each row of `cold` (`len == vocab_size - hot_vocab`).
    cold_ids: Vec<u32>,
    vocab_size: usize,
    hidden_size: usize,
    device: Device,
    /// Exact maximum L2 norm across all dequantized rows in `cold`, precomputed once at load time.
    cold_max_row_norm: f32,
}

impl std::fmt::Debug for FrequencyBucketedHead {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FrequencyBucketedHead")
            .field("vocab_size", &self.vocab_size)
            .field("hot_size", &self.hot_ids.len())
            .field("hidden_size", &self.hidden_size)
            .field("cold_max_row_norm", &self.cold_max_row_norm)
            .finish()
    }
}

impl FrequencyBucketedHead {
    /// Partition a dense `[vocab, hidden]` weight tensor into a hot bucket (`hot_ids`, quantized to
    /// `hot_dtype`) and a cold tail bucket (remaining rows, quantized to `cold_dtype`).
    pub fn from_dense_partition(
        weight: &Tensor,
        hot_ids: Vec<u32>,
        hot_dtype: GgmlDType,
        cold_dtype: GgmlDType,
        device: &Device,
    ) -> Result<Self> {
        let (vocab_size, _hidden_size) = weight.dims2()?;
        if hot_ids.is_empty() || hot_ids.len() >= vocab_size {
            bail!(
                "FrequencyBucketedHead: hot_ids len {} must be in 1..{vocab_size}",
                hot_ids.len()
            );
        }
        let mut is_hot = vec![false; vocab_size];
        for &id in &hot_ids {
            let idx = id as usize;
            if idx >= vocab_size {
                bail!("FrequencyBucketedHead: hot id {id} >= vocab_size {vocab_size}");
            }
            if is_hot[idx] {
                bail!("FrequencyBucketedHead: duplicate hot id {id}");
            }
            is_hot[idx] = true;
        }
        let cold_ids: Vec<u32> = (0..vocab_size as u32)
            .filter(|&id| !is_hot[id as usize])
            .collect();

        let w_cpu = weight.to_device(&Device::Cpu)?.to_dtype(DType::F32)?;
        let hot_idx = Tensor::from_vec(hot_ids.clone(), (hot_ids.len(),), &Device::Cpu)?;
        let cold_idx = Tensor::from_vec(cold_ids.clone(), (cold_ids.len(),), &Device::Cpu)?;

        let hot_w = w_cpu.index_select(&hot_idx, 0)?;
        let cold_w = w_cpu.index_select(&cold_idx, 0)?;

        let hot_qt = QTensor::quantize(&hot_w, hot_dtype)?;
        let cold_qt = QTensor::quantize(&cold_w, cold_dtype)?;
        Self::from_quantized_buckets(hot_qt, cold_qt, hot_ids, cold_ids, device)
    }

    /// Build from already-quantized `hot` and `cold` `[bucket_rows, hidden]` `QTensor`s.
    pub fn from_quantized_buckets(
        hot_qt: QTensor,
        cold_qt: QTensor,
        hot_ids: Vec<u32>,
        cold_ids: Vec<u32>,
        device: &Device,
    ) -> Result<Self> {
        let (hot_rows, hidden_size) = hot_qt.shape().dims2()?;
        let (cold_rows, cold_hidden) = cold_qt.shape().dims2()?;
        if hidden_size != cold_hidden {
            bail!("FrequencyBucketedHead: hidden mismatch {hidden_size} != {cold_hidden}");
        }
        if hot_rows != hot_ids.len() || cold_rows != cold_ids.len() {
            bail!("FrequencyBucketedHead: bucket row count mismatch with id tables");
        }
        let vocab_size = hot_rows + cold_rows;

        // Precompute exact maximum L2 row norm on the quantized cold weight (post-quantization
        // dequantized rows!) so the Cauchy-Schwarz upper bound is exact for `cold.forward(h)`.
        let cold_deq = cold_qt
            .dequantize(&Device::Cpu)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let mut cold_max_row_norm = 0.0f32;
        for row in cold_deq.chunks_exact(hidden_size) {
            let norm = row.iter().map(|&v| v * v).sum::<f32>().sqrt();
            if norm > cold_max_row_norm {
                cold_max_row_norm = norm;
            }
        }
        // Small safety margin for FP32 rounding in dot products.
        cold_max_row_norm *= 1.0 + 1e-5;

        let hot_dev = if hot_qt.device().same_device(device) {
            hot_qt
        } else {
            let raw = hot_qt.data()?;
            hanzo_ml::quantized::ggml_file::qtensor_from_ggml(
                hot_qt.dtype(),
                &raw,
                vec![hot_rows, hidden_size],
                device,
            )?
        };
        let cold_dev = if cold_qt.device().same_device(device) {
            cold_qt
        } else {
            let raw = cold_qt.data()?;
            hanzo_ml::quantized::ggml_file::qtensor_from_ggml(
                cold_qt.dtype(),
                &raw,
                vec![cold_rows, hidden_size],
                device,
            )?
        };

        Ok(Self {
            hot: QMatMul::from_qtensor(hot_dev)?,
            cold: QMatMul::from_qtensor(cold_dev)?,
            hot_ids,
            cold_ids,
            vocab_size,
            hidden_size,
            device: device.clone(),
            cold_max_row_norm,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn hot_size(&self) -> usize {
        self.hot_ids.len()
    }

    pub fn cold_max_row_norm(&self) -> f32 {
        self.cold_max_row_norm
    }

    /// Exact lossless greedy decode for a single hidden vector `h` (`[1, hidden]` or `[1, 1, hidden]`).
    /// Skips the cold bucket whenever `max(hot_logits) > ||h||_2 * cold_max_row_norm`.
    pub fn forward_greedy_exact(&self, h: &Tensor) -> Result<GreedyHeadOutput> {
        let h_2d = h.reshape((1, self.hidden_size))?.to_dtype(DType::F32)?;
        let h_vec = h_2d.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;
        let h_norm = h_vec.iter().map(|&v| v * v).sum::<f32>().sqrt();

        let hot_logits = self
            .hot
            .forward(&h_2d)?
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let (mut best_tok, mut best_val) = (self.hot_ids[0], f32::NEG_INFINITY);
        for (&tok, &val) in self.hot_ids.iter().zip(hot_logits.iter()) {
            if val > best_val || (val == best_val && tok < best_tok) {
                best_val = val;
                best_tok = tok;
            }
        }

        let tail_upper_bound = h_norm * self.cold_max_row_norm;
        if best_val > tail_upper_bound {
            return Ok(GreedyHeadOutput {
                token_id: best_tok,
                max_logit: best_val,
                cold_evaluated: false,
            });
        }

        let cold_logits = self
            .cold
            .forward(&h_2d)?
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        for (&tok, &val) in self.cold_ids.iter().zip(cold_logits.iter()) {
            if val > best_val || (val == best_val && tok < best_tok) {
                best_val = val;
                best_tok = tok;
            }
        }

        Ok(GreedyHeadOutput {
            token_id: best_tok,
            max_logit: best_val,
            cold_evaluated: true,
        })
    }

    /// Evaluate both buckets and scatter into full `[..., vocab_size]` logits (for non-greedy
    /// sampling or logprobs).
    pub fn forward_full_logits(&self, h: &Tensor) -> Result<Tensor> {
        let orig_dims = h.dims().to_vec();
        let out_dtype = h.dtype();
        let dev = h.device().clone();
        let m = h.elem_count() / self.hidden_size;
        let h_2d = h.reshape((m, self.hidden_size))?.to_dtype(DType::F32)?;

        let hot_vals = self
            .hot
            .forward(&h_2d)?
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let cold_vals = self
            .cold
            .forward(&h_2d)?
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;

        let hot_n = self.hot_ids.len();
        let cold_n = self.cold_ids.len();
        let mut full = vec![0.0f32; m * self.vocab_size];
        for row in 0..m {
            let dst = &mut full[row * self.vocab_size..(row + 1) * self.vocab_size];
            for (j, &id) in self.hot_ids.iter().enumerate() {
                dst[id as usize] = hot_vals[row * hot_n + j];
            }
            for (j, &id) in self.cold_ids.iter().enumerate() {
                dst[id as usize] = cold_vals[row * cold_n + j];
            }
        }
        let mut out_dims = orig_dims;
        *out_dims.last_mut().unwrap() = self.vocab_size;
        Tensor::from_vec(full, out_dims, &Device::Cpu)?
            .to_device(&dev)?
            .to_dtype(out_dtype)
    }
}

impl FrequencyBucketedHead {
    /// Partition a single quantized `[vocab, hidden]` `QTensor` into a prefix hot bucket
    /// (`0..hot_vocab` in its native dtype) and cold tail (`hot_vocab..vocab` in `cold_dtype`).
    pub fn from_qtensor_hot_prefix(
        qt: &QTensor,
        hot_vocab: usize,
        cold_dtype: GgmlDType,
        device: &Device,
    ) -> Result<Self> {
        let (vocab_size, _hidden) = qt.shape().dims2()?;
        let hot_n = hot_vocab.clamp(1, vocab_size.saturating_sub(1));
        let hot_ids: Vec<u32> = (0..hot_n as u32).collect();
        let dense = qt.dequantize(&Device::Cpu)?;
        Self::from_dense_partition(&dense, hot_ids, qt.dtype(), cold_dtype, device)
    }
}

impl QuantizedSerde for FrequencyBucketedHead {
    fn name(&self) -> &'static str {
        "frequency_bucketed_head"
    }
}

impl QuantMethod for FrequencyBucketedHead {
    fn new(_method: QuantMethodConfig) -> Result<Self> {
        bail!("FrequencyBucketedHead must be constructed via from_quantized_buckets or from_dense_partition")
    }

    fn dequantize_w(&self) -> Result<Tensor> {
        let eye = Tensor::eye(self.hidden_size, DType::F32, &self.device)?;
        self.forward_full_logits(&eye)?.t()?.contiguous()
    }

    fn forward_raw(&self, a: &Tensor) -> Result<Tensor> {
        self.forward_full_logits(a)
    }

    fn quantized_act_type(&self) -> Option<DType> {
        Some(DType::F32)
    }

    fn dtype_and_device(&self) -> (DType, Device) {
        (DType::F32, self.device.clone())
    }

    fn add_delta_w(&self, _delta: &Tensor) -> Result<Arc<dyn QuantMethod>> {
        bail!("FrequencyBucketedHead does not support add_delta_w")
    }

    fn apply_isq(
        self: Arc<Self>,
        _dtype: Option<IsqType>,
        _device: Device,
        _n_quantized: &AtomicUsize,
        _imatrix_weight: Option<Vec<f32>>,
        _guard: QuantizeOntoGuard,
    ) -> Result<Arc<dyn QuantMethod>> {
        Ok(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frequency_bucketed_head_lossless_early_exit_and_full_scatter_parity() -> Result<()> {
        let vocab = 64usize;
        let hidden = 128usize;
        // Rows 0..16 are hot (with row 3 strongly aligned to +e_0..e_31);
        // rows 16..64 are cold (with row 50 aligned to -e_0..e_31 and small magnitude elsewhere).
        let mut w_data = vec![0.0f32; vocab * hidden];
        for v in 0..vocab {
            for c in 0..hidden {
                w_data[v * hidden + c] = if v == 3 && c < 32 {
                    1.0
                } else if v == 50 && c < 32 {
                    -0.35
                } else {
                    (((v * 13 + c * 7) % 9) as f32 - 4.0) * 0.015
                };
            }
        }
        let w = Tensor::from_vec(w_data, (vocab, hidden), &Device::Cpu)?;
        let hot_ids: Vec<u32> = (0..16).collect();
        let head = FrequencyBucketedHead::from_dense_partition(
            &w,
            hot_ids,
            GgmlDType::Q8_0,
            GgmlDType::PQ2_0,
            &Device::Cpu,
        )?;

        // Case 1: Hot token (id=3) dominates Cauchy-Schwarz tail upper bound -> early exit!
        let mut h_hot_vec = vec![0.0f32; hidden];
        for v in &mut h_hot_vec[..32] {
            *v = 1.0;
        }
        let h_hot = Tensor::from_vec(h_hot_vec, (1, hidden), &Device::Cpu)?;
        let g_hot = head.forward_greedy_exact(&h_hot)?;
        assert_eq!(g_hot.token_id, 3);
        assert!(
            !g_hot.cold_evaluated,
            "Cauchy-Schwarz certificate must skip cold tail when hot logit dominates"
        );

        // Full scatter must agree on exact argmax & value.
        let full_hot = head.forward_full_logits(&h_hot)?.flatten_all()?.to_vec1::<f32>()?;
        let (full_tok, full_val) = full_hot
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap();
        assert_eq!(full_tok as u32, g_hot.token_id);
        assert!((full_val - g_hot.max_logit).abs() < 1e-4);

        // Case 2: Cold token (id=50) wins -> certificate does not trigger, cold bucket runs,
        // and exact cold token id=50 is returned!
        let mut h_cold_vec = vec![0.0f32; hidden];
        for v in &mut h_cold_vec[..32] {
            *v = -1.0;
        }
        let h_cold = Tensor::from_vec(h_cold_vec, (1, hidden), &Device::Cpu)?;
        let g_cold = head.forward_greedy_exact(&h_cold)?;
        assert_eq!(g_cold.token_id, 50);
        assert!(g_cold.cold_evaluated);

        let full_cold = head.forward_full_logits(&h_cold)?.flatten_all()?.to_vec1::<f32>()?;
        let (full_cold_tok, full_cold_val) = full_cold
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap();
        assert_eq!(full_cold_tok as u32, g_cold.token_id);
        assert!((full_cold_val - g_cold.max_logit).abs() < 1e-4);
        Ok(())
    }
}
