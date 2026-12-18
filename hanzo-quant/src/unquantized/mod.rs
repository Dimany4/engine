use std::{
    borrow::Cow,
    io::Cursor,
    sync::{atomic::AtomicUsize, Arc},
};

use byteorder::{LittleEndian, ReadBytesExt};
use hanzo_ml::{quantized::GgmlDType, DType, Device, DeviceLocation, Result, Tensor};
use hanzo_nn::Linear;

use crate::{
    generate_isq, generate_isq_imatrix,
    hqq::{HqqAxis, HqqBits, HqqConfig, HqqLayer, ISQ_HQQ_DEFAULT_OPT_STEPS, ISQ_HQQ_GROUP_SIZE},
    utils::{deserialize_tensor, serialize_tensor, version_is_compatible, UQFF_VERSION},
    AfqBits, AfqGroupSize, AfqLayer, FP8Linear, GgufMatMul, ImatrixLayerStats, IsqType,
    QuantMethod, QuantMethodConfig, QuantizeOntoGuard, QuantizedSerde, QuantizedSerdeType,
};

#[derive(Debug)]
pub struct UnquantLinear {
    w: Tensor,
    b: Option<Tensor>,
    stats: Option<ImatrixLayerStats>,
}

impl QuantMethod for UnquantLinear {
    fn new(method: QuantMethodConfig) -> hanzo_ml::Result<Self>
    where
        Self: Sized,
    {
        match method {
            QuantMethodConfig::Gguf { .. }
            | QuantMethodConfig::GptqAwq { .. }
            | QuantMethodConfig::Hqq { .. }
            | QuantMethodConfig::Dummy
            | QuantMethodConfig::FP8 { .. }
            | QuantMethodConfig::Bnb { .. }
            | QuantMethodConfig::BlockwiseFP8 { .. }
            | QuantMethodConfig::PerTensorFP8 { .. }
            | QuantMethodConfig::Afq { .. }
            | QuantMethodConfig::MXFP4 { .. }
            | QuantMethodConfig::NVFP4 { .. } => unreachable!(),
            QuantMethodConfig::Unquantized(l) => Ok(Self {
                w: l.weight().clone(),
                b: l.bias().cloned(),
                stats: None,
            }),
        }
    }

    fn dequantize_w(&self) -> Result<Tensor> {
        Ok(self.w.clone())
    }

    fn forward_raw(&self, a: &Tensor) -> Result<Tensor> {
        // Align activation dtype to weight dtype when callers pass mixed precision
        // (e.g. BF16 hidden states into F32 GDN alpha/beta projections, or F32 GDN
        // prefill output into BF16 out_proj). Zero-cost when dtypes already match.
        let a_cast;
        let a = if a.dtype() != self.w.dtype() {
            a_cast = a.to_dtype(self.w.dtype())?;
            &a_cast
        } else {
            a
        };

        // Try custom GEMV for small-batch decode (batch_size <= MAX_GEMV_BATCH_SIZE)
        #[cfg(feature = "cuda")]
        if !a.track_op() && !self.w.track_op() && crate::gemv::should_use_gemv(a, &self.w) {
            return crate::gemv::gemv(a, &self.w, self.b.as_ref());
        }

        if let Some(stats) = &self.stats {
            stats.process(a)?;
        }

        // Flatten leading batch/sequence dimensions of `a` into a single 2D `[M, K]` GEMM against
        // `self.w [N, K]` instead of calling `self.w.broadcast_left(bsize)`.
        //
        // Broadcasting `self.w` by `bsize` both:
        // 1. Overflows CUDA's 32-bit element limit (`i32::MAX`) on large projections like
        //    `lm_head [248320, 2048]` whenever `bsize >= 5` (e.g. `10 * 248320 * 2048 =
        //    5,085,593,600 > 2,147,483,647`), and
        // 2. Forces degenerate B-way strided batched GEMMs instead of one coalesced 2D GEMM.
        let (a_mat, out_dims): (Tensor, Option<Vec<usize>>) =
            if self.w.rank() == 2 && a.rank() >= 3 {
                let dims = a.dims();
                let k = dims[dims.len() - 1];
                let m: usize = dims[..dims.len() - 1].iter().product();
                let out_features = self.w.dim(0)?;
                let mut out_dims = dims.to_vec();
                out_dims[dims.len() - 1] = out_features;
                if m == 0 {
                    return Tensor::zeros(out_dims, a.dtype(), a.device());
                }
                let a_2d = a.contiguous()?.reshape((m, k))?;
                (a_2d, Some(out_dims))
            } else {
                (a.clone(), None)
            };

        let y = match a_mat.device().location() {
            DeviceLocation::Cpu => {
                #[cfg(feature = "accelerate")]
                {
                    let original_dtype = a_mat.dtype();
                    let a_f32 = a_mat.to_dtype(DType::F32)?;
                    let w_f32 = self.w.t()?.to_dtype(DType::F32)?;
                    let res = a_f32.matmul(&w_f32)?;
                    let res = match self.b.as_ref() {
                        Some(b) => res.broadcast_add(&b.to_dtype(DType::F32)?)?,
                        None => res,
                    };
                    res.to_dtype(original_dtype)?
                }
                #[cfg(not(feature = "accelerate"))]
                {
                    let res = a_mat.matmul(&self.w.t()?)?;
                    match self.b.as_ref() {
                        Some(b) => res.broadcast_add(b)?,
                        None => res,
                    }
                }
            }
            _ => {
                let res = a_mat.matmul(&self.w.t()?)?;
                match self.b.as_ref() {
                    Some(b) => res.broadcast_add(b)?,
                    None => res,
                }
            }
        };

        match out_dims {
            Some(dims) => y.reshape(dims),
            None => Ok(y),
        }
    }

    fn gather_forward_raw(&self, a: &Tensor, indices: &Tensor) -> Result<Tensor> {
        // Weights are [num_experts, out_features, in_features]
        // For Metal path:
        //   - a: (b_size, seq_len, 1, 1, hidden_dim) - 5D
        //   - indices: (b_size, seq_len, num_experts_per_tok) - 3D
        // For CUDA path:
        //   - a: (num_tokens, 1, hidden_dim) - 3D
        //   - indices: (num_tokens, num_experts_per_tok) - 2D

        let w = &self.w;
        let (_num_experts, out_features, _in_features) = w.dims3()?;

        match a.dims() {
            // Metal path: 5D input (b_size, seq_len, 1, 1, hidden_dim)
            &[b_size, seq_len, 1, 1, hidden_dim] => {
                let (_b, _s, num_experts_per_tok) = indices.dims3()?;
                // Flatten indices to select experts
                let flat_indices = indices.reshape((b_size * seq_len * num_experts_per_tok,))?;

                // Select expert weights: [b*s*k, out_features, in_features]
                let selected_w = w.index_select(&flat_indices, 0)?;

                // Reshape input: [b*s, hidden_dim]
                let a_flat = a.reshape((b_size * seq_len, hidden_dim))?;

                // For each token, we need to compute with each selected expert
                // Broadcast a to match: [b*s, 1, hidden_dim] -> [b*s, k, hidden_dim]
                let a_expanded = a_flat
                    .unsqueeze(1)?
                    .broadcast_as((b_size * seq_len, num_experts_per_tok, hidden_dim))?
                    .reshape((b_size * seq_len * num_experts_per_tok, hidden_dim))?;

                // Matmul: [b*s*k, hidden_dim] @ [b*s*k, hidden_dim, out_features] -> [b*s*k, out_features]
                let result = a_expanded
                    .unsqueeze(1)?
                    .matmul(&selected_w.transpose(1, 2)?)?
                    .squeeze(1)?;

                // Reshape back to [b, s, k, out_features]
                result.reshape((b_size, seq_len, num_experts_per_tok, out_features))
            }
            // CUDA path: 3D input (num_tokens, 1, hidden_dim)
            &[num_tokens, 1, hidden_dim] => {
                let (_, num_experts_per_tok) = indices.dims2()?;

                // Flatten indices
                let flat_indices = indices.reshape((num_tokens * num_experts_per_tok,))?;

                // Select expert weights: [n*k, out_features, in_features]
                let selected_w = w.index_select(&flat_indices, 0)?;

                // Broadcast input: [n, 1, hidden] -> [n, k, hidden] -> [n*k, hidden]
                let a_expanded = a
                    .broadcast_as((num_tokens, num_experts_per_tok, hidden_dim))?
                    .reshape((num_tokens * num_experts_per_tok, hidden_dim))?;

                // Matmul: [n*k, hidden] @ [n*k, hidden, out] -> [n*k, out]
                let result = a_expanded
                    .unsqueeze(1)?
                    .matmul(&selected_w.transpose(1, 2)?)?
                    .squeeze(1)?;

                // Reshape to [n, k, out]
                result.reshape((num_tokens, num_experts_per_tok, out_features))
            }
            &[num_tokens, num_experts_per_tok, hidden_dim] => {
                let (indices_num_tokens, indices_num_experts_per_tok) = indices.dims2()?;
                if num_tokens != indices_num_tokens
                    || num_experts_per_tok != indices_num_experts_per_tok
                {
                    hanzo_ml::bail!(
                        "UnquantLinear::gather_forward: input shape {:?} does not match indices shape {:?}",
                        a.dims(),
                        indices.dims()
                    );
                }

                let flat_indices = indices.reshape((num_tokens * num_experts_per_tok,))?;
                let selected_w = w.index_select(&flat_indices, 0)?;
                let a_flat = a.reshape((num_tokens * num_experts_per_tok, hidden_dim))?;

                let result = a_flat
                    .unsqueeze(1)?
                    .matmul(&selected_w.transpose(1, 2)?)?
                    .squeeze(1)?;

                result.reshape((num_tokens, num_experts_per_tok, out_features))
            }
            dims => {
                hanzo_ml::bail!(
                    "UnquantLinear::gather_forward: unsupported input shape {:?}",
                    dims
                );
            }
        }
    }

    fn quantized_act_type(&self) -> Option<DType> {
        None
    }

    fn add_delta_w(&self, delta: &Tensor) -> Result<Arc<dyn QuantMethod>> {
        Ok(Arc::new(Self {
            w: (&self.w + delta)?,
            b: self.b.clone(),
            stats: self.stats.clone(),
        }))
    }

    fn dtype_and_device(&self) -> (DType, hanzo_ml::Device) {
        (self.w.dtype(), self.w.device().clone())
    }

    fn apply_isq(
        self: Arc<Self>,
        dtype: Option<IsqType>,
        device: Device,
        n_quantized: &AtomicUsize,
        imatrix_weight: Option<Vec<f32>>,
        guard: QuantizeOntoGuard,
    ) -> Result<Arc<dyn QuantMethod>> {
        match dtype {
            /*Some(IsqType::HQQ1 | IsqType::HQQ2 | IsqType::HQQ3 | */
            Some(IsqType::HQQ4 | IsqType::HQQ8) => {
                let _acquired_quantize_guard = guard.acquire(&device);
                if imatrix_weight.is_some() {
                    // TODO just warn?
                    hanzo_ml::bail!("HQQ does not support imatrix.");
                }

                n_quantized.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let bits = match dtype.unwrap() {
                    IsqType::HQQ8 => HqqBits::Eight,
                    IsqType::HQQ4 => HqqBits::Four,
                    // IsqType::HQQ3 => HqqBits::Three,
                    // IsqType::HQQ2 => HqqBits::Two,
                    // IsqType::HQQ1 => HqqBits::One,
                    _ => unreachable!(),
                };
                let cfg = HqqConfig {
                    bits,
                    group_size: ISQ_HQQ_GROUP_SIZE.try_into()?,
                    axis: HqqAxis::Zero,
                    optimization_steps: ISQ_HQQ_DEFAULT_OPT_STEPS,
                    round_zeros: false,
                    channel_wise: true,
                };
                let res = HqqLayer::quantize(&self.w.to_device(&device)?, &device, cfg)?;
                if let Some(bias) = &self.b {
                    let bias = bias
                        .to_device(&device)?
                        .to_dtype(res.dtype_and_device().0)?;
                    Ok(Arc::new(res.with_bias(bias)))
                } else {
                    Ok(Arc::new(res))
                }
            }
            Some(IsqType::AFQ2 | IsqType::AFQ3 | IsqType::AFQ4 | IsqType::AFQ6 | IsqType::AFQ8) => {
                let _acquired_quantize_guard = guard.acquire(&device);
                if imatrix_weight.is_some() {
                    // TODO just warn?
                    hanzo_ml::bail!("AFQ does not support imatrix.");
                }

                n_quantized.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let bits = match dtype.unwrap() {
                    IsqType::AFQ8 => AfqBits::Eight,
                    IsqType::AFQ6 => AfqBits::Six,
                    IsqType::AFQ4 => AfqBits::Four,
                    IsqType::AFQ3 => AfqBits::Three,
                    IsqType::AFQ2 => AfqBits::Two,
                    _ => unreachable!(),
                };

                Ok(Arc::new(AfqLayer::new(QuantMethodConfig::Afq {
                    weight: self.w.to_device(&device)?,
                    bias: self.b.as_ref().map(|b| b.to_device(&device).unwrap()),
                    bits,
                    group_size: AfqGroupSize::default(),
                })?))
            }
            Some(
                IsqType::Q2K
                | IsqType::Q3K
                | IsqType::Q4K
                | IsqType::Q4_0
                | IsqType::Q4_1
                | IsqType::Q5K
                | IsqType::Q5_0
                | IsqType::Q5_1
                | IsqType::Q6K
                | IsqType::Q8K
                | IsqType::Q8_0
                | IsqType::Q8_1,
            ) => {
                let dtype: GgmlDType = dtype.unwrap().try_into()?;
                let res = if let Some(imatrix_weight) = imatrix_weight {
                    generate_isq_imatrix!(self.w, imatrix_weight, device, dtype, n_quantized, guard)
                } else {
                    generate_isq!(self.w, device, dtype, n_quantized, guard)
                };
                Ok(Arc::new(GgufMatMul::new(QuantMethodConfig::Gguf {
                    q_weight: res,
                    b: self
                        .b
                        .as_ref()
                        .map(|b| b.to_dtype(DType::F32).unwrap().to_device(&device).unwrap()),
                })?))
            }
            Some(IsqType::F8E4M3) => {
                let _acquired_quantize_guard = guard.acquire(&device);
                if imatrix_weight.is_some() {
                    // TODO just warn?
                    hanzo_ml::bail!("F8E4M3 does not support imatrix.");
                }

                let w = self.w.to_device(&device)?;
                let b = if let Some(b) = &self.b {
                    Some(b.to_device(&device)?)
                } else {
                    None
                };
                Ok(Arc::new(FP8Linear::new(QuantMethodConfig::FP8 {
                    lin: Linear::new(w, b),
                    dtype: DType::F8E4M3,
                })?))
            }
            Some(IsqType::MXFP4) => {
                let _acquired_quantize_guard = guard.acquire(&device);
                if imatrix_weight.is_some() {
                    hanzo_ml::bail!("MXFP4 does not support imatrix.");
                }

                n_quantized.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let w = self.w.to_device(&device)?;
                let b = self.b.as_ref().map(|b| b.to_device(&device)).transpose()?;
                crate::MXFP4Layer::quantize(&w, b, &device)
            }
            Some(IsqType::F8Q8) => {
                let _acquired_quantize_guard = guard.acquire(&device);
                if imatrix_weight.is_some() {
                    hanzo_ml::bail!("F8Q8 does not support imatrix.");
                }

                let w = self.w.to_device(&device)?;
                let b = if let Some(b) = &self.b {
                    Some(b.to_device(&device)?)
                } else {
                    None
                };
                Ok(Arc::new(crate::F8Q8Linear::from_weight(&w, b)?))
            }
            None => {
                let _acquired_quantize_guard = guard.acquire(&device);
                // Ignore imatrix altogether

                let w = self.w.to_device(&device)?;
                let b = if let Some(b) = &self.b {
                    Some(b.to_device(&device)?)
                } else {
                    None
                };
                Ok(Arc::new(UnquantLinear::new(
                    QuantMethodConfig::Unquantized(Linear::new(w, b)),
                )?))
            }
        }
    }

    fn unquant_weight_bias(&self) -> Option<(Tensor, Option<Tensor>)> {
        Some((self.w.clone(), self.b.clone()))
    }

    fn begin_track_stats(&mut self) -> Result<()> {
        self.stats = Some(ImatrixLayerStats::new(&self.w, self.w.device())?);
        Ok(())
    }

    fn end_track_stats(&self) -> Result<Tensor> {
        if let Some(stats) = &self.stats {
            let imatrix = stats.compute_imatrix()?;
            stats.clear()?;
            Ok(imatrix)
        } else {
            hanzo_ml::bail!("`{}` does not support tracking stats.", self.name())
        }
    }
}

// Serialization structure:
//
// -----------------------
// UQFF version, u32, little endian
// -----------------------
// ISQ type (1 for unquantized), u8, little endian
// -----------------------
// Whether bias data is included, u8 boolean
// -----------------------
// Weight tensor data generated by `serialize_tensor`. Refer to its docs for layout.
// -----------------------
// [OPTIONAL] Bias tensor data generated by `serialize_tensor`. Refer to its docs for layout.
// -----------------------

impl QuantizedSerde for UnquantLinear {
    fn isq_serde_supported(&self) -> bool {
        true
    }
    fn name(&self) -> &'static str {
        "unquant-linear"
    }
    fn serialize(&self) -> Result<Cow<'_, [u8]>> {
        self.serialize_with_bias(self.b.clone())
    }
    fn serialize_with_bias(&self, bias: Option<Tensor>) -> Result<Cow<'_, [u8]>> {
        let mut buffer = Vec::new();

        // Version is always first!

        buffer.extend(&UQFF_VERSION.to_le_bytes());

        // ISQ type for unquant is 1
        buffer.push(QuantizedSerdeType::Unquant as u8);

        // Has bias
        buffer.push(bias.is_some() as u8);

        // Weight
        serialize_tensor(&mut buffer, &self.w)?;

        if let Some(bias) = &bias {
            // Bias
            serialize_tensor(&mut buffer, bias)?;
        }

        Ok(Cow::from(buffer))
    }

    fn deserialize(
        data: Cow<[u8]>,
        device: &Device,
        _comm: &Arc<crate::Comm>,
        guard: QuantizeOntoGuard,
    ) -> Result<Arc<dyn QuantMethod>>
    where
        Self: Sized,
    {
        let mut buffer = Cursor::new(data);

        let version = buffer.read_u32::<LittleEndian>()?;
        if let Err(e) = version_is_compatible(version) {
            return Err(hanzo_ml::Error::wrap(e));
        }

        let isq_type = buffer.read_u8()? as usize;
        if isq_type != QuantizedSerdeType::Unquant as usize {
            hanzo_ml::bail!(
                "ISQ type ({isq_type}) doesn't match expected type {}",
                QuantizedSerdeType::Unquant as usize
            );
        }

        let has_bias = buffer.read_u8()? != 0;

        let _acquired_load_guard = guard.acquire(device);
        let w = deserialize_tensor(&mut buffer, device)?;

        let b = if has_bias {
            Some(deserialize_tensor(&mut buffer, device)?)
        } else {
            None
        };

        Ok(Arc::new(Self { w, b, stats: None }))
    }
    fn deserialize_ext_bias(
        data: Cow<[u8]>,
        device: &Device,
        guard: QuantizeOntoGuard,
    ) -> Result<(Arc<dyn QuantMethod>, Option<Tensor>)>
    where
        Self: Sized,
    {
        let mut buffer = Cursor::new(data);

        let version = buffer.read_u32::<LittleEndian>()?;
        if let Err(e) = version_is_compatible(version) {
            return Err(hanzo_ml::Error::wrap(e));
        }

        let isq_type = buffer.read_u8()? as usize;
        if isq_type != QuantizedSerdeType::Unquant as usize {
            hanzo_ml::bail!(
                "ISQ type ({isq_type}) doesn't match expected type {}",
                QuantizedSerdeType::Unquant as usize
            );
        }

        let has_bias = buffer.read_u8()? != 0;

        let _acquired_load_guard = guard.acquire(device);
        let w = deserialize_tensor(&mut buffer, device)?;

        let b = if has_bias {
            Some(deserialize_tensor(&mut buffer, device)?)
        } else {
            None
        };

        Ok((
            Arc::new(Self {
                w,
                b: None,
                stats: None,
            }),
            b,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_layer(device: &Device) -> Result<UnquantLinear> {
        let weight = Tensor::from_vec(
            vec![1f32, 0., 0., 0., 1., 0., 0., 0., 1., 1., 1., 1.],
            (2, 2, 3),
            device,
        )?;
        <UnquantLinear as QuantMethod>::new(QuantMethodConfig::Unquantized(Linear::new(
            weight, None,
        )))
    }

    #[test]
    fn gather_forward_expands_single_route_input() -> Result<()> {
        let device = Device::Cpu;
        let layer = test_layer(&device)?;
        let input = Tensor::from_vec(vec![1f32, 2., 3., 4., 5., 6.], (2, 1, 3), &device)?;
        let indices = Tensor::from_vec(vec![0u32, 1, 1, 0], (2, 2), &device)?;

        let output = layer.gather_forward(&input, &indices)?;

        assert_eq!(output.dims(), &[2, 2, 2]);
        assert_eq!(
            output.flatten_all()?.to_vec1::<f32>()?,
            &[1., 2., 3., 6., 6., 15., 4., 5.]
        );
        Ok(())
    }

    #[test]
    fn gather_forward_accepts_per_route_input() -> Result<()> {
        let device = Device::Cpu;
        let layer = test_layer(&device)?;
        let input = Tensor::from_vec(vec![1f32, 2., 3., 4., 5., 6.], (1, 2, 3), &device)?;
        let indices = Tensor::from_vec(vec![0u32, 1], (1, 2), &device)?;

        let output = layer.gather_forward(&input, &indices)?;

        assert_eq!(output.dims(), &[1, 2, 2]);
        assert_eq!(output.flatten_all()?.to_vec1::<f32>()?, &[1., 2., 6., 15.]);
        Ok(())
    }

    #[test]
    fn forward_aligns_mixed_bf16_and_f32_dtypes() -> Result<()> {
        let device = Device::Cpu;
        // BF16 activation into F32 weights (GDN in_proj_a / in_proj_b path).
        let w_f32 = Tensor::from_vec(vec![1f32, 2., 3., 4.], (2, 2), &device)?;
        let lin_f32 = UnquantLinear::new(QuantMethodConfig::Unquantized(Linear::new(w_f32, None)))?;
        let x_bf16 = Tensor::from_vec(vec![2f32, 3.], (1, 1, 2), &device)?.to_dtype(DType::BF16)?;
        let out_f32 = lin_f32.forward(&x_bf16)?;
        assert_eq!(out_f32.dtype(), DType::F32);
        assert_eq!(out_f32.flatten_all()?.to_vec1::<f32>()?, &[8., 18.]);

        // F32 activation into BF16 weights (GDN prefill out_proj path).
        let w_bf16 =
            Tensor::from_vec(vec![1f32, 2., 3., 4.], (2, 2), &device)?.to_dtype(DType::BF16)?;
        let lin_bf16 =
            UnquantLinear::new(QuantMethodConfig::Unquantized(Linear::new(w_bf16, None)))?;
        let x_f32 = Tensor::from_vec(vec![2f32, 3.], (1, 1, 2), &device)?;
        let out_bf16 = lin_bf16.forward(&x_f32)?;
        assert_eq!(out_bf16.dtype(), DType::BF16);
        assert_eq!(
            out_bf16
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?,
            &[8., 18.]
        );
        Ok(())
    }

    #[test]
    fn forward_flattens_3d_and_4d_batches_without_broadcasting_weight() -> Result<()> {
        let device = Device::Cpu;
        // Weight [4, 3] with and without bias [4], tested on 3D [10, 1, 3] (mirrors B=10 lm_head
        // decode that previously overflowed i32::MAX via w.broadcast_left(10)), non-contiguous
        // 3D, and 4D [2, 5, 2, 3].
        let w = Tensor::from_vec(
            vec![1f32, 2., 3., 4., 5., 6., -1., 0., 1., 2., -2., 0.5],
            (4, 3),
            &device,
        )?;
        let b = Tensor::from_vec(vec![0.5f32, -1.0, 2.0, 0.25], (4,), &device)?;

        let lin_no_bias =
            UnquantLinear::new(QuantMethodConfig::Unquantized(Linear::new(w.clone(), None)))?;
        let lin_bias = UnquantLinear::new(QuantMethodConfig::Unquantized(Linear::new(
            w.clone(),
            Some(b.clone()),
        )))?;

        // 3D [10, 1, 3]
        let x3_vals: Vec<f32> = (0..30).map(|i| (i as f32) * 0.25 - 1.5).collect();
        let x3 = Tensor::from_vec(x3_vals.clone(), (10, 1, 3), &device)?;
        let y3_nb = lin_no_bias.forward(&x3)?;
        let y3_b = lin_bias.forward(&x3)?;
        assert_eq!(y3_nb.dims(), &[10, 1, 4]);
        assert_eq!(y3_b.dims(), &[10, 1, 4]);

        let ref_2d = Tensor::from_vec(x3_vals, (10, 3), &device)?.matmul(&w.t()?)?;
        let ref_nb = ref_2d.reshape((10, 1, 4))?.flatten_all()?.to_vec1::<f32>()?;
        let ref_b = ref_2d
            .broadcast_add(&b)?
            .reshape((10, 1, 4))?
            .flatten_all()?
            .to_vec1::<f32>()?;
        assert_eq!(y3_nb.flatten_all()?.to_vec1::<f32>()?, ref_nb);
        assert_eq!(y3_b.flatten_all()?.to_vec1::<f32>()?, ref_b);

        // Non-contiguous 3D input (transposed [1, 10, 3] -> [10, 1, 3])
        let x3_nc = x3.reshape((1, 10, 3))?.transpose(0, 1)?;
        assert_eq!(
            lin_bias.forward(&x3_nc)?.flatten_all()?.to_vec1::<f32>()?,
            ref_b
        );

        // 4D [2, 5, 2, 3]
        let x4_vals: Vec<f32> = (0..60).map(|i| (i as f32) * 0.1 - 2.0).collect();
        let x4 = Tensor::from_vec(x4_vals.clone(), (2, 5, 2, 3), &device)?;
        let y4 = lin_bias.forward(&x4)?;
        assert_eq!(y4.dims(), &[2, 5, 2, 4]);
        let ref_4 = Tensor::from_vec(x4_vals, (20, 3), &device)?
            .matmul(&w.t()?)?
            .broadcast_add(&b)?
            .reshape((2, 5, 2, 4))?
            .flatten_all()?
            .to_vec1::<f32>()?;
        assert_eq!(y4.flatten_all()?.to_vec1::<f32>()?, ref_4);
        Ok(())
    }
}
