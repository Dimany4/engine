use std::collections::HashMap;

use hanzo_ml::{DType, Device, Result, Tensor};
#[allow(unused_imports)]
use hanzo_paged_attn::{kv_scale_update, paged_attention, reshape_and_cache};

pub(crate) const KV_SCALE_UPDATE_ITERATION: i32 = 128;
#[cfg(all(feature = "cuda", target_family = "unix"))]
use std::sync::atomic::AtomicBool;
use std::sync::atomic::{AtomicI32, Ordering};

/// FlashInfer covers most shapes and rejects the rest; say so once, not once per token.
#[cfg(all(feature = "cuda", target_family = "unix"))]
static FLASHINFER_DECODE_FELL_BACK: AtomicBool = AtomicBool::new(false);

use crate::{
    attention::{AttentionMask, SdpaParams},
    layers::Sdpa,
    paged_attention::{
        AttentionBackendKind, _PAD_SLOT_ID, FLASHINFER_DECODE_MAX_HEAD_SIZE,
        STANDARD_PAGED_ATTENTION_MAX_HEAD_SIZE,
    },
    pipeline::text_models_inputs_processor::{
        FlashKMeta, FlashParams, PagedAttentionInputMetadata,
    },
};
#[cfg(all(feature = "cuda", target_family = "unix"))]
use crate::{
    paged_attention::{
        FLASHINFER_PREFILL_MAX_HEAD_SIZE, FLASHINFER_TENSOR_CORE_DECODE_ENABLED,
        FLASHINFER_TENSOR_CORE_DECODE_MAX_HEAD_SIZE,
    },
    pipeline::text_models_inputs_processor::FLASHINFER_PREFILL_MAX_GROUP_SIZE,
};
#[cfg(all(feature = "cuda", target_family = "unix"))]
use hanzo_paged_attn::{
    flashinfer_decode, flashinfer_prefill, gather_kv_cache_flashinfer, reshape_and_cache_flashinfer,
};

fn resolve_tensor_for_device(
    tensors: &HashMap<hanzo_ml::DeviceLocation, Tensor>,
    device: &Device,
    what: &str,
) -> Result<Tensor> {
    if let Some(tensor) = tensors.get(&device.location()) {
        return Ok(tensor.clone());
    }
    if let Some(tensor) = tensors.values().next() {
        return tensor.to_device(device);
    }
    hanzo_ml::bail!("Missing {what} tensor for {:?}", device.location())
}

fn cumulative_seqlens_from_lengths(lengths: &[usize], device: &Device) -> Result<Tensor> {
    let mut cumulative = Vec::with_capacity(lengths.len() + 1);
    cumulative.push(0u32);
    for &len in lengths {
        #[allow(clippy::cast_possible_truncation)]
        cumulative.push(cumulative.last().copied().unwrap_or(0) + len as u32);
    }
    Tensor::new(&cumulative[..], &Device::Cpu)?.to_device(device)
}

fn block_aligned_window_start(full_len: usize, window: usize, block_size: usize) -> usize {
    let window_start = full_len.saturating_sub(window);
    (window_start / block_size) * block_size
}

fn block_aligned_window_len_for_query(
    full_len: usize,
    query_len: usize,
    window: usize,
    block_size: usize,
) -> usize {
    let block_start = block_aligned_window_start(full_len, window, block_size);
    let query_start = full_len.saturating_sub(query_len);
    if block_start <= query_start {
        full_len - block_start
    } else {
        full_len
    }
}

fn cache_block_size(key_cache: &Tensor, value_cache: &Tensor) -> Result<usize> {
    match AttentionBackendKind::from_cache(key_cache, value_cache) {
        AttentionBackendKind::FlashInfer => Ok(key_cache.dims4()?.2),
        // int8-packed key cache [nb, nkv, block_size, wpt, 1] carries block_size at index 2;
        // the f32 Standard layout [nb, nkv, head_size/x, block_size, x] carries it at index 3.
        AttentionBackendKind::Standard if key_cache.dtype() == DType::U32 => {
            Ok(key_cache.dims5()?.2)
        }
        AttentionBackendKind::Standard => Ok(key_cache.dims5()?.3),
    }
}

fn cache_kv_shape(key_cache: &Tensor, value_cache: &Tensor) -> Result<(usize, usize)> {
    match AttentionBackendKind::from_cache(key_cache, value_cache) {
        AttentionBackendKind::FlashInfer => {
            let (_, num_kv_heads, _, head_size) = key_cache.dims4()?;
            Ok((num_kv_heads, head_size))
        }
        // Packed U32 quantized KV cache (Int8 / Q4 / Q3): decode exact head_size from shape.
        AttentionBackendKind::Standard if key_cache.dtype() == DType::U32 => {
            let k_dims = key_cache.dims5()?;
            let v_dims = value_cache.dims4()?;
            if let Some(fmt) =
                hanzo_paged_attn::kv_quant::PackedKvFormat::from_cache_shapes(k_dims, v_dims)
            {
                Ok((k_dims.1, fmt.head_size()))
            } else {
                let (_, num_kv_heads, _block_size, wpt, _) = k_dims;
                Ok((num_kv_heads, (wpt - 1) * 4))
            }
        }
        AttentionBackendKind::Standard => {
            let (_, num_kv_heads, head_size_blocks, _, x) = key_cache.dims5()?;
            Ok((num_kv_heads, head_size_blocks * x))
        }
    }
}

fn cache_input_is_packed(tensor: &Tensor) -> Result<bool> {
    let (_, heads, head_size) = tensor.dims3()?;
    let stride = tensor.stride();
    Ok(stride[2] == 1 && stride[1] == head_size && stride[0] == heads * head_size)
}

fn write_kv_cache(
    key: &Tensor,
    value: &Tensor,
    k_scale: Option<&Tensor>,
    v_scale: Option<&Tensor>,
    key_cache: &mut Tensor,
    value_cache: &mut Tensor,
    slot_mapping: &Tensor,
) -> Result<()> {
    let key_packed;
    let key = if cache_input_is_packed(key)? {
        key
    } else {
        key_packed = key.contiguous()?;
        &key_packed
    };
    let value_packed;
    let value = if cache_input_is_packed(value)? {
        value
    } else {
        value_packed = value.contiguous()?;
        &value_packed
    };
    match AttentionBackendKind::from_cache(key_cache, value_cache) {
        AttentionBackendKind::FlashInfer => {
            #[cfg(all(feature = "cuda", target_family = "unix"))]
            {
                reshape_and_cache_flashinfer(key, value, key_cache, value_cache, slot_mapping)
            }
            #[cfg(not(all(feature = "cuda", target_family = "unix")))]
            {
                unreachable!("FlashInfer cache is only available with CUDA")
            }
        }
        AttentionBackendKind::Standard => reshape_and_cache(
            key,
            value,
            k_scale,
            v_scale,
            key_cache,
            value_cache,
            slot_mapping,
        ),
    }
}

fn gather_kv_cache_for_layout(
    key_cache: &Tensor,
    value_cache: &Tensor,
    k_scale: Option<&Tensor>,
    v_scale: Option<&Tensor>,
    block_tables: &Tensor,
    cu_kv: &Tensor,
    dtype: DType,
) -> Result<(Tensor, Tensor)> {
    match AttentionBackendKind::from_cache(key_cache, value_cache) {
        AttentionBackendKind::FlashInfer => {
            #[cfg(all(feature = "cuda", target_family = "unix"))]
            {
                gather_kv_cache_flashinfer(key_cache, value_cache, block_tables, cu_kv, dtype)
            }
            #[cfg(not(all(feature = "cuda", target_family = "unix")))]
            {
                unreachable!("FlashInfer cache is only available with CUDA")
            }
        }
        AttentionBackendKind::Standard => hanzo_paged_attn::gather_kv_cache(
            key_cache,
            value_cache,
            k_scale,
            v_scale,
            block_tables,
            cu_kv,
            dtype,
        ),
    }
}

fn new_token_lens_from_slot_mapping(
    slot_mapping: &Tensor,
    batch_size: usize,
    seq_len: usize,
) -> Result<Vec<usize>> {
    let slot_mapping_cpu = slot_mapping.to_device(&Device::Cpu)?;
    let slot_mapping_cpu = if slot_mapping_cpu.dims().len() == 2 {
        slot_mapping_cpu
    } else {
        slot_mapping_cpu.reshape((batch_size, seq_len))?
    };
    let rows: Vec<Vec<i64>> = match slot_mapping_cpu.dtype() {
        DType::I64 => slot_mapping_cpu.to_vec2::<i64>()?,
        DType::I32 => slot_mapping_cpu
            .to_vec2::<i32>()?
            .into_iter()
            .map(|row| row.into_iter().map(i64::from).collect())
            .collect(),
        DType::U32 => slot_mapping_cpu
            .to_vec2::<u32>()?
            .into_iter()
            .map(|row| row.into_iter().map(|v| i64::from(v as i32)).collect())
            .collect(),
        other => hanzo_ml::bail!("unexpected slot_mapping dtype {other:?}"),
    };
    Ok(rows
        .into_iter()
        .map(|row| row.into_iter().filter(|&slot| slot != _PAD_SLOT_ID).count())
        .collect())
}

fn unpack_gathered_kv(
    packed: &Tensor,
    kv_lens: &[usize],
    num_kv_heads: usize,
    head_size: usize,
    device: &Device,
) -> Result<Tensor> {
    let max_kv = kv_lens.iter().copied().max().unwrap_or(0);
    let mut start = 0;
    let mut unpacked = Vec::with_capacity(kv_lens.len());

    for &kv_len in kv_lens {
        let mut seq = packed
            .narrow(0, start, kv_len)?
            .transpose(0, 1)?
            .unsqueeze(0)?;
        if kv_len < max_kv {
            let pad = Tensor::zeros(
                (1, num_kv_heads, max_kv - kv_len, head_size),
                packed.dtype(),
                device,
            )?;
            seq = Tensor::cat(&[&seq, &pad], 2)?;
        }
        unpacked.push(seq);
        start += kv_len;
    }

    if unpacked.len() == 1 {
        return Ok(unpacked.pop().unwrap());
    }
    Tensor::cat(&unpacked, 0)
}

fn adjust_kv_mask(mask: &Tensor, kv_seq_len: usize) -> Result<Tensor> {
    let mask_dims = mask.dims();
    match mask.rank() {
        2 if mask_dims[1] > kv_seq_len => mask.narrow(1, mask_dims[1] - kv_seq_len, kv_seq_len),
        3 if mask_dims[2] > kv_seq_len => mask.narrow(2, mask_dims[2] - kv_seq_len, kv_seq_len),
        4 if mask_dims[3] > kv_seq_len => mask.narrow(3, mask_dims[3] - kv_seq_len, kv_seq_len),
        _ => Ok(mask.clone()),
    }
}

fn supports_packed_varlen_sdpa(query: &Tensor) -> bool {
    crate::attention::fused_varlen(query.device(), query.dtype())
}

fn resolve_decode_kv_len(
    input_metadata: &PagedAttentionInputMetadata,
    use_full: bool,
    device_context_lens: Option<&Tensor>,
) -> usize {
    if use_full {
        input_metadata
            .full_paged_context_lens_cpu
            .as_ref()
            .and_then(|v| v.iter().copied().max())
            .or(input_metadata.full_max_context_len)
    } else {
        input_metadata
            .paged_context_lens_cpu
            .as_ref()
            .and_then(|v| v.iter().copied().max())
            .or(input_metadata.max_context_len)
    }
    .or_else(|| {
        device_context_lens
            .and_then(|t| t.to_device(&Device::Cpu).ok())
            .and_then(|t| match t.dtype() {
                DType::U32 => t
                    .to_vec1::<u32>()
                    .ok()
                    .and_then(|v| v.into_iter().max())
                    .map(|v| v as usize),
                DType::I32 => t
                    .to_vec1::<i32>()
                    .ok()
                    .and_then(|v| v.into_iter().max())
                    .map(|v| v as usize),
                _ => None,
            })
    })
    .unwrap_or(0)
}

#[allow(clippy::too_many_arguments)]
fn try_paged_lsa(
    query_4d: &Tensor,
    key_cache: &Tensor,
    value_cache: &Tensor,
    k_scale: Option<&Tensor>,
    v_scale: Option<&Tensor>,
    block_tables: &Tensor,
    block_tables_row0_cpu: Option<&[usize]>,
    kv_len: usize,
    allow_tail_close: bool,
    attention_mask: &AttentionMask,
    alibi_slopes: Option<&Tensor>,
    sdpa_params: &SdpaParams,
    flash_params: Option<&FlashParams>,
) -> Result<Option<Tensor>> {
    let Some(lsa_cfg) = crate::attention::LsaConfig::global() else {
        return Ok(None);
    };
    let policy_lsa_cfg;
    let lsa_cfg: &crate::attention::LsaConfig = match crate::policy::active_qsa_top_k() {
        Some(top_k) => {
            policy_lsa_cfg = lsa_cfg.with_policy_top_k(top_k, kv_len);
            &policy_lsa_cfg
        }
        None => &lsa_cfg,
    };
    let (batch_size, attention_heads, seq_len, head_size) = query_4d.dims4()?;
    if batch_size != 1
        || !lsa_cfg.active_for_seq_len(kv_len)
        || sdpa_params.sliding_window.is_some()
        || sdpa_params.sinks.is_some()
        || alibi_slopes.is_some()
        || flash_params.is_some_and(|fp| !fp.causal)
        || key_cache.dtype() == DType::U32
    {
        return Ok(None);
    }

    let block_size = cache_block_size(key_cache, value_cache)?;
    let needed_blocks = kv_len.div_ceil(block_size);
    let bt_owned: Vec<usize>;
    let bt_usize: &[usize] = if let Some(row0) = block_tables_row0_cpu {
        if needed_blocks == 0 || row0.is_empty() {
            return Ok(None);
        }
        let take_cols = needed_blocks.min(row0.len());
        &row0[..take_cols]
    } else {
        let max_bt_cols = block_tables.dim(1)?;
        let take_cols = needed_blocks.min(max_bt_cols);
        if take_cols == 0 {
            return Ok(None);
        }
        let bt_row_tensor = block_tables
            .narrow(0, 0, 1)?
            .narrow(1, 0, take_cols)?
            .to_device(&Device::Cpu)?;
        let bt_vec: Vec<i32> = match bt_row_tensor.dtype() {
            DType::I32 => bt_row_tensor.flatten_all()?.to_vec1::<i32>()?,
            DType::U32 => bt_row_tensor
                .flatten_all()?
                .to_vec1::<u32>()?
                .into_iter()
                .map(|v| v as i32)
                .collect(),
            other => hanzo_ml::bail!("unexpected block_tables dtype {other:?}"),
        };
        bt_owned = bt_vec.iter().map(|&v| v as usize).collect();
        &bt_owned
    };

    let dev = query_4d.device();
    let dtype = query_4d.dtype();
    let q_offset = kv_len.saturating_sub(seq_len);

    let out = crate::attention::paged_lsa_sdpa(
        query_4d,
        &crate::attention::PagedKvGather {
            key_cache,
            block_size,
            block_table: bt_usize,
            kv_len,
            q_offset,
            allow_tail_close,
        },
        |start_tok, end_tok| {
            let gather_start = (start_tok / block_size) * block_size;
            let first_blk = gather_start / block_size;
            let last_blk = end_tok.div_ceil(block_size).min(bt_usize.len());
            let gather_len = end_tok - gather_start;
            let bt_slice = block_tables
                .narrow(0, 0, 1)?
                .narrow(1, first_blk, last_blk - first_blk)?
                .contiguous()?;
            let cu_kv = Tensor::from_slice(&[0u32, gather_len as u32], (2,), dev)?;
            let (k_g, v_g) = gather_kv_cache_for_layout(
                key_cache,
                value_cache,
                k_scale,
                v_scale,
                &bt_slice,
                &cu_kv,
                dtype,
            )?;
            let offset = start_tok - gather_start;
            let slice_len = end_tok - start_tok;
            let k_4d = k_g
                .narrow(0, offset, slice_len)?
                .unsqueeze(0)?
                .transpose(1, 2)?;
            let v_4d = v_g
                .narrow(0, offset, slice_len)?
                .unsqueeze(0)?
                .transpose(1, 2)?;
            Ok((k_4d, v_4d))
        },
        sdpa_params,
        lsa_cfg,
    )?;

    if !matches!(attention_mask, AttentionMask::None) {
        Ok(Some(out))
    } else {
        Ok(Some(out.transpose(1, 2)?.contiguous()?.reshape((
            seq_len,
            attention_heads,
            head_size,
        ))?))
    }
}

pub struct PagedAttention {
    alibi_slopes: Option<Tensor>,
    k_scale: Option<Tensor>,
    v_scale: Option<Tensor>,
    kv_updated_times: AtomicI32,
}

impl PagedAttention {
    pub fn new(head_dim: usize, device: &Device, alibi_slopes: Option<Vec<f32>>) -> Result<Self> {
        let alibi_slopes = if let Some(alibi_slopes) = alibi_slopes {
            assert_eq!(alibi_slopes.len(), head_dim);
            Some(Tensor::new(alibi_slopes, device)?)
        } else {
            None
        };
        Ok(Self {
            alibi_slopes,
            k_scale: Some(Tensor::new(1f32, device)?),
            v_scale: Some(Tensor::new(1f32, device)?),
            kv_updated_times: AtomicI32::new(0),
        })
    }

    pub fn kv_scales(&self) -> (Option<&Tensor>, Option<&Tensor>) {
        (self.k_scale.as_ref(), self.v_scale.as_ref())
    }

    fn maybe_update_kv_scales(
        &self,
        key: &Tensor,
        value: &Tensor,
        key_cache: &Tensor,
    ) -> Result<()> {
        if key_cache.dtype() == DType::F8E4M3 {
            let (Some(k_scale), Some(v_scale)) = (&self.k_scale, &self.v_scale) else {
                hanzo_ml::bail!(
                    "F8E4M3 paged KV cache requires initialized k_scale and v_scale tensors"
                );
            };
            if self.kv_updated_times.load(Ordering::Relaxed) < KV_SCALE_UPDATE_ITERATION {
                kv_scale_update(key, value, k_scale, v_scale)?;
                self.kv_updated_times.fetch_add(1, Ordering::Relaxed);
            }
        }
        Ok(())
    }

    #[allow(
        clippy::too_many_arguments,
        clippy::cast_possible_truncation,
        unused_variables
    )]
    fn forward_impl(
        &self,
        query: &Tensor,
        key: &Tensor,
        value: &Tensor,
        attention_mask: &AttentionMask,
        mut key_cache: Option<Tensor>,
        mut value_cache: Option<Tensor>,
        input_metadata: &PagedAttentionInputMetadata,
        sdpa_params: &SdpaParams,
        flash_params: Option<&FlashParams>,
        write_cache: bool,
    ) -> Result<Tensor> {
        if write_cache {
            if let Some(ref key_cache) = key_cache {
                self.maybe_update_kv_scales(key, value, key_cache)?;
            }
        }

        let slot_mapping_full = input_metadata
            .slot_mappings
            .get(&query.device().location())
            .unwrap();
        let dims = slot_mapping_full.dims();
        let slot_mapping = if dims.len() > 1 {
            &slot_mapping_full.flatten(0, dims.len() - 1)?
        } else {
            slot_mapping_full
        };

        let (batch_size, attention_heads, seq_len, head_size) = query.shape().dims4()?;
        let (key_value_heads, kv_head_size) = if !write_cache {
            cache_kv_shape(
                key_cache.as_ref().expect("missing donor key cache"),
                value_cache.as_ref().expect("missing donor value cache"),
            )?
        } else {
            let (_, key_value_heads, _, kv_head_size) = key.shape().dims4()?;
            (key_value_heads, kv_head_size)
        };
        if kv_head_size != head_size {
            hanzo_ml::bail!(
                "paged attention query/cache head dim mismatch: query={head_size}, kv={kv_head_size}"
            );
        }

        // For models with per-layer sliding windows (GPT-OSS, Gemma2):
        // - Full-attention layers (sliding_window == None) use the full block tables.
        // - Sliding-window layers (sliding_window == Some) use the windowed block tables.
        // If full_block_tables is not populated, fall back to the regular block_tables.
        let use_full = sdpa_params.sliding_window.is_none()
            && (input_metadata.full_block_tables.is_some()
                || input_metadata.full_paged_kv_indptr.is_some());

        let resolve_block_tables = |dev: &hanzo_ml::DeviceLocation| -> Option<&Tensor> {
            if use_full {
                input_metadata.full_block_tables.as_ref()?.get(dev)
            } else {
                input_metadata.block_tables.as_ref()?.get(dev)
            }
        };
        let resolve_context_lens = |dev: &hanzo_ml::DeviceLocation| -> Option<&Tensor> {
            if use_full {
                input_metadata.full_context_lens.as_ref()?.get(dev)
            } else {
                input_metadata.context_lens.as_ref()?.get(dev)
            }
        };

        let alibi_slopes = if let Some(alibi_slopes) = self.alibi_slopes.as_ref() {
            Some(alibi_slopes.to_device(query.device())?)
        } else {
            None
        };

        // === Prefix cache / donor-gather prompt path ===
        // Entered when:
        //  - write_cache=true  AND num_cached_tokens is set (prefix cache hit)
        //  - write_cache=false AND attention_mask is set  (donor cache prompt)
        // The gather path needs block_tables. During calibration forwards
        // there is no paged cache, so block_tables is None — skip to the
        // regular prompt path.
        let has_block_tables = input_metadata.block_tables.is_some();
        let has_cached_prefix = input_metadata.num_cached_tokens.is_some();
        let mask_is_prefill = !matches!(attention_mask, AttentionMask::None);
        let single_token_first_prompt = input_metadata.is_first_prompt_chunk && seq_len == 1;
        let use_gather_path = if write_cache {
            input_metadata.gathers_prefix()
        } else {
            (has_cached_prefix || mask_is_prefill || single_token_first_prompt) && has_block_tables
        };

        if use_gather_path {
            let block_tables = resolve_block_tables(&query.device().location()).unwrap();
            let context_lens = resolve_context_lens(&query.device().location()).unwrap();
            // Write new tokens to cache (skipped for donor/shared layers)
            if write_cache && key_cache.as_ref().is_some_and(|_| value_cache.is_some()) {
                let k_flat = key
                    .transpose(1, 2)?
                    .reshape(((), key_value_heads, head_size))?;
                let v_flat = value
                    .transpose(1, 2)?
                    .reshape(((), key_value_heads, head_size))?;
                let key_cache = key_cache.as_mut().unwrap();
                let value_cache = value_cache.as_mut().unwrap();
                write_kv_cache(
                    &k_flat,
                    &v_flat,
                    self.k_scale.as_ref(),
                    self.v_scale.as_ref(),
                    key_cache,
                    value_cache,
                    slot_mapping,
                )?;
            }

            assert!(
                alibi_slopes.is_none(),
                "alibi slopes not supported in prefix cache path"
            );

            let device = query.device();

            let new_token_lens =
                new_token_lens_from_slot_mapping(slot_mapping_full, batch_size, seq_len)?;
            let query_lens = input_metadata
                .query_lens
                .clone()
                .unwrap_or_else(|| new_token_lens.clone());
            let full_kv_lens =
                if let Some(num_cached_tokens) = input_metadata.num_cached_tokens.as_ref() {
                    num_cached_tokens
                        .iter()
                        .zip(query_lens.iter())
                        .map(|(&cached, &query_len)| cached + query_len)
                        .collect::<Vec<_>>()
                } else {
                    new_token_lens.clone()
                };
            let kv_lens = if let Some(window) = sdpa_params.sliding_window {
                if !use_full {
                    let block_size = cache_block_size(
                        key_cache.as_ref().unwrap(),
                        value_cache.as_ref().unwrap(),
                    )?;
                    full_kv_lens
                        .iter()
                        .zip(query_lens.iter())
                        .map(|(&len, &query_len)| {
                            block_aligned_window_len_for_query(len, query_len, window, block_size)
                        })
                        .collect::<Vec<_>>()
                } else {
                    full_kv_lens
                }
            } else {
                full_kv_lens
            };

            if kv_lens.len() == 1 && crate::attention::LsaConfig::global().is_some() {
                let bt_row0_cpu = if use_full {
                    input_metadata
                        .full_block_tables_row0_cpu
                        .as_deref()
                        .or(input_metadata.block_tables_row0_cpu.as_deref())
                } else {
                    input_metadata.block_tables_row0_cpu.as_deref()
                }
                .map(Vec::as_slice);
                if let Some(att) = try_paged_lsa(
                    query,
                    key_cache.as_ref().unwrap(),
                    value_cache.as_ref().unwrap(),
                    self.k_scale.as_ref(),
                    self.v_scale.as_ref(),
                    block_tables,
                    bt_row0_cpu,
                    kv_lens[0],
                    seq_len == 1 || seq_len > 64,
                    attention_mask,
                    alibi_slopes.as_ref(),
                    sdpa_params,
                    flash_params,
                )? {
                    return Ok(att);
                }
            }

            // Resolve cu_seqlens_kv: scheduler-provided for prefix cache hits,
            // or synthesize it from the actual slot-mapping lengths on first prompt.
            let cu_kv = if sdpa_params.sliding_window.is_none() {
                if let Some(map) = input_metadata.cu_seqlens_kv.as_ref() {
                    resolve_tensor_for_device(map, device, "cu_seqlens_kv")?
                } else {
                    cumulative_seqlens_from_lengths(&kv_lens, device)?
                }
            } else {
                cumulative_seqlens_from_lengths(&kv_lens, device)?
            };

            // Gather all K/V from paged cache into contiguous tensors.
            let (k_gathered, v_gathered) = hanzo_paged_attn::gather_kv_cache(
                key_cache.as_ref().unwrap(),
                value_cache.as_ref().unwrap(),
                self.k_scale.as_ref(),
                self.v_scale.as_ref(),
                block_tables,
                &cu_kv,
                query.dtype(),
            )?;
            let max_kv = kv_lens.iter().copied().max().unwrap_or(0);
            let adjusted_mask = match attention_mask {
                AttentionMask::Custom(t) => AttentionMask::Custom(adjust_kv_mask(t, max_kv)?),
                other => other.clone(),
            };

            // Fix corner chunking case for paged-attn SWA prefill (#2183): the
            // packed-varlen path also needs the KV-length-adjusted mask, not the
            // raw attention mask. Compute it once, up front, for both branches.
            let max_kv = kv_lens.iter().copied().max().unwrap_or(0);
            let adjusted_mask = match attention_mask {
                AttentionMask::Custom(t) => AttentionMask::Custom(adjust_kv_mask(t, max_kv)?),
                other => other.clone(),
            };

            if supports_packed_varlen_sdpa(query) {
                let cu_q = if let Some(fp) = flash_params {
                    if !fp.cumulative_seqlens_q.is_empty() {
                        resolve_tensor_for_device(
                            &fp.cumulative_seqlens_q,
                            device,
                            "cumulative_seqlens_q",
                        )?
                    } else {
                        cumulative_seqlens_from_lengths(&query_lens, device)?
                    }
                } else {
                    cumulative_seqlens_from_lengths(&query_lens, device)?
                };

                // gathered: (total_kv, kv_heads, dim) -> (1, kv_heads, total_kv, dim)
                let k_4d = k_gathered.unsqueeze(0)?.transpose(1, 2)?;
                let v_4d = v_gathered.unsqueeze(0)?.transpose(1, 2)?;

                let mut cu_q_map = HashMap::new();
                cu_q_map.insert(device.location(), cu_q);
                let mut cu_kv_map = HashMap::new();
                cu_kv_map.insert(device.location(), cu_kv);
                let prefix_flash_params = FlashParams {
                    max_q: query_lens.iter().copied().max().unwrap_or(0) as u32,
                    cumulative_seqlens_q: cu_q_map,
                    logical_k: FlashKMeta {
                        max: kv_lens.iter().copied().max().unwrap_or(0) as u32,
                        cumulative_seqlens: cu_kv_map,
                    },
                    sliding_k: None,
                    // No FlashParams means a causal decoder (the quantized text models); only an
                    // explicit `causal: false` asks for bidirectional attention.
                    causal: query_lens.iter().any(|&len| len > 1)
                        && flash_params.map_or(true, |fp| fp.causal),
                };

                return Sdpa.run_attention(
                    query,
                    &k_4d,
                    &v_4d,
                    &adjusted_mask,
                    Some(&prefix_flash_params),
                    sdpa_params,
                );
            }

            let k_batched =
                unpack_gathered_kv(&k_gathered, &kv_lens, key_value_heads, head_size, device)?;
            let v_batched =
                unpack_gathered_kv(&v_gathered, &kv_lens, key_value_heads, head_size, device)?;
            // Non-packed SDPA (Metal/Vulkan/CPU) has no flash_params causal flag; if a model
            // omitted its explicit mask on a continuing prefill chunk (`!is_first_prompt_chunk`),
            // synthesize the exact causal mask over `(seq_len, max_kv)` so chunked prefill stays
            // mathematically identical across all models and backends.
            let adjusted_mask = if matches!(adjusted_mask, AttentionMask::None)
                && seq_len > 1
                && flash_params.map_or(true, |fp| fp.causal)
            {
                let past_len = max_kv.saturating_sub(seq_len);
                crate::layers_masker::CausalMasker.make_causal_mask(
                    &Tensor::zeros((batch_size, seq_len), DType::U32, device)?,
                    &[past_len].as_slice(),
                    query.dtype(),
                    &crate::layers_masker::CausalMaskConfig {
                        sliding_window: sdpa_params.sliding_window,
                        force_custom: true,
                    },
                )?
            } else {
                adjusted_mask
            };

            return Sdpa.run_attention(
                query,
                &k_batched,
                &v_batched,
                &adjusted_mask,
                None,
                sdpa_params,
            );
        }

        // === Regular prompt path (no prefix cache, write_cache=true only) ===

        // === FlashInfer paged causal prefill (default on for qualifying CUDA models) ===
        // Replaces the eager cutlass-GEMM + softmax_f32 prompt attention with the in-tree
        // BatchPrefillWithPagedKVCache kernel (MaskMode::kCausal baked into the native dispatch, so
        // causality is not a caller parameter). The kernel reads the paged K/V cache, so this chunk's
        // K/V are written first; it therefore covers both the is_first (Custom mask) and later-chunk
        // (mask=None) prompt forwards, which for GGUF/quantized models otherwise both run the eager
        // path (their causal mask is Custom, which never reaches the dense flash path). The returned
        // shape matches the caller's mask-keyed reshape in the model forward. The guards below fall
        // through to the eager path for any shape the kernel does not cover; FLASHINFER_PREFILL=0
        // forces eager.
        #[cfg(all(feature = "cuda", target_family = "unix"))]
        if crate::perf_flags::flashinfer_prefill_enabled()
            && write_cache
            && seq_len > 1
            && input_metadata.has_prefill_plan(use_full)
            && query.dtype() != DType::F32
            && alibi_slopes.is_none()
            && sdpa_params.sinks.is_none()
            && sdpa_params.sliding_window.is_none()
            && matches!(head_size, 64 | 128 | 256)
            && key_value_heads != 0
            && attention_heads % key_value_heads == 0
            && attention_heads / key_value_heads <= FLASHINFER_PREFILL_MAX_GROUP_SIZE
        {
            if let (Some(mut kc), Some(mut vc)) = (key_cache.clone(), value_cache.clone()) {
                if matches!(
                    AttentionBackendKind::from_cache(&kc, &vc),
                    AttentionBackendKind::FlashInfer
                ) {
                    let dev = query.device().location();
                    // Write this chunk's K/V into the paged cache so the causal kernel attends the
                    // chunk's own keys (mirrors the eager path's post-attention write below).
                    let k3 = key
                        .transpose(1, 2)?
                        .reshape(((), key_value_heads, head_size))?;
                    let v3 = value
                        .transpose(1, 2)?
                        .reshape(((), key_value_heads, head_size))?;
                    write_kv_cache(
                        &k3,
                        &v3,
                        self.k_scale.as_ref(),
                        self.v_scale.as_ref(),
                        &mut kc,
                        &mut vc,
                        slot_mapping,
                    )?;
                    if batch_size == 1 && crate::attention::LsaConfig::global().is_some() {
                        if let Some(bt) = resolve_block_tables(&dev) {
                            let kv_len = if use_full {
                                input_metadata.full_max_context_len.unwrap_or(seq_len)
                            } else {
                                input_metadata.max_context_len.unwrap_or(seq_len)
                            };
                            let bt_row0_cpu = if use_full {
                                input_metadata
                                    .full_block_tables_row0_cpu
                                    .as_deref()
                                    .or(input_metadata.block_tables_row0_cpu.as_deref())
                            } else {
                                input_metadata.block_tables_row0_cpu.as_deref()
                            }
                            .map(Vec::as_slice);
                            if let Some(att) = try_paged_lsa(
                                query,
                                &kc,
                                &vc,
                                self.k_scale.as_ref(),
                                self.v_scale.as_ref(),
                                bt,
                                bt_row0_cpu,
                                kv_len,
                                true,
                                attention_mask,
                                alibi_slopes.as_ref(),
                                sdpa_params,
                                flash_params,
                            )? {
                                return Ok(att);
                            }
                        }
                    }
                    let q3 = query
                        .transpose(1, 2)?
                        .reshape((batch_size * seq_len, attention_heads, head_size))?
                        .contiguous()?;
                    let fi = input_metadata.flashinfer_prefill_metadata(&dev, use_full)?;
                    let out = flashinfer_prefill(
                        &q3,
                        &kc,
                        &vc,
                        fi.paged_kv_indptr,
                        fi.paged_kv_indices,
                        fi.paged_kv_last_page_len,
                        fi.q_indptr,
                        fi.request_indices,
                        fi.qo_tile_indices,
                        fi.kv_tile_indices,
                        fi.o_indptr,
                        fi.kv_chunk_size,
                        fi.block_valid_mask,
                        batch_size,
                        sdpa_params.softmax_scale,
                        sdpa_params.sliding_window,
                        sdpa_params.softcap,
                    )?;
                    return if attention_mask.is_custom() {
                        Ok(out
                            .reshape((batch_size, seq_len, attention_heads, head_size))?
                            .transpose(1, 2)?
                            .contiguous()?)
                    } else {
                        Ok(out)
                    };
                }
            }
        }

        #[allow(clippy::cast_possible_truncation)]
        let single_token_first_prompt =
            write_cache && input_metadata.is_first_prompt_chunk && seq_len == 1;
        let att = if matches!(attention_mask, AttentionMask::None) && !single_token_first_prompt {
            None
        } else {
            Some(Sdpa.run_attention(
                query,
                key,
                value,
                attention_mask,
                flash_params,
                sdpa_params,
            )?)
        };

        if let Some(att) = att {
            if write_cache && key_cache.as_ref().is_some_and(|_| value_cache.is_some()) {
                let (key, value) = if seq_len > 1 {
                    let k = key
                        .transpose(1, 2)?
                        .reshape(((), key_value_heads, head_size))?;
                    let v = value
                        .transpose(1, 2)?
                        .reshape(((), key_value_heads, head_size))?;
                    (k, v)
                } else {
                    (
                        key.reshape(((), key_value_heads, head_size))?,
                        value.reshape(((), key_value_heads, head_size))?,
                    )
                };
                let key_cache = key_cache.as_mut().unwrap();
                let value_cache = value_cache.as_mut().unwrap();
                write_kv_cache(
                    &key,
                    &value,
                    self.k_scale.as_ref(),
                    self.v_scale.as_ref(),
                    key_cache,
                    value_cache,
                    slot_mapping,
                )?;
            }
            // Return result in prefill or first prefix chunk
            return Ok(att);
        }

        // === Decode path ===
        // paged-attn expects [batch_size, num_tokens, num_heads, head_size]
        let query_4d = query;
        let query = if seq_len > 1 {
            query_4d
                .transpose(1, 2)?
                .reshape(((), attention_heads, head_size))?
        } else {
            query_4d.reshape(((), attention_heads, head_size))?
        };
        let (key, value) = if write_cache {
            if seq_len > 1 {
                (
                    Some(
                        key.transpose(1, 2)?
                            .reshape(((), key_value_heads, head_size))?,
                    ),
                    Some(
                        value
                            .transpose(1, 2)?
                            .reshape(((), key_value_heads, head_size))?,
                    ),
                )
            } else {
                (
                    Some(key.reshape(((), key_value_heads, head_size))?),
                    Some(value.reshape(((), key_value_heads, head_size))?),
                )
            }
        } else {
            (None, None)
        };

        if write_cache && key_cache.as_ref().is_some_and(|_| value_cache.is_some()) {
            let key_cache = key_cache.as_mut().unwrap();
            let value_cache = value_cache.as_mut().unwrap();
            write_kv_cache(
                key.as_ref().unwrap(),
                value.as_ref().unwrap(),
                self.k_scale.as_ref(),
                self.v_scale.as_ref(),
                key_cache,
                value_cache,
                slot_mapping,
            )?;
        }

        #[allow(clippy::cast_possible_truncation)]
        let dev = query.device().location();

        if batch_size == 1 && crate::attention::LsaConfig::global().is_some() {
            if let (Some(bt), Some(kc), Some(vc)) = (
                resolve_block_tables(&dev),
                key_cache.as_ref(),
                value_cache.as_ref(),
            ) {
                let kv_len =
                    resolve_decode_kv_len(input_metadata, use_full, resolve_context_lens(&dev));
                let bt_row0_cpu = if use_full {
                    input_metadata
                        .full_block_tables_row0_cpu
                        .as_deref()
                        .or(input_metadata.block_tables_row0_cpu.as_deref())
                } else {
                    input_metadata.block_tables_row0_cpu.as_deref()
                }
                .map(Vec::as_slice);
                if let Some(att) = try_paged_lsa(
                    query_4d,
                    kc,
                    vc,
                    self.k_scale.as_ref(),
                    self.v_scale.as_ref(),
                    bt,
                    bt_row0_cpu,
                    kv_len,
                    seq_len == 1 || seq_len > 64,
                    attention_mask,
                    alibi_slopes.as_ref(),
                    sdpa_params,
                    flash_params,
                )? {
                    return Ok(att);
                }
            }
        }

        let attention_backend = AttentionBackendKind::from_cache(
            key_cache.as_ref().unwrap(),
            value_cache.as_ref().unwrap(),
        );
        let decode_head_size_limit = match attention_backend {
            AttentionBackendKind::FlashInfer => FLASHINFER_DECODE_MAX_HEAD_SIZE,
            AttentionBackendKind::Standard => STANDARD_PAGED_ATTENTION_MAX_HEAD_SIZE,
        };

        // Canonical DSL Paged FlashAttention (d=64/128/256, F32/F16/BF16, GQA-native): placed
        // BEFORE the `head_size > decode_head_size_limit` gather fallback so d=256 (e.g. Zen 6 27B)
        // attends directly over the paged KV cache without materializing a contiguous gather copy.
        if attention_backend == AttentionBackendKind::Standard
            && alibi_slopes.is_none()
            && sdpa_params.sinks.is_none()
            && self.k_scale.is_none()
            && self.v_scale.is_none()
            && hanzo_ml::quantized::dsl::flash_impl() == hanzo_ml::quantized::dsl::QkImpl::Dsl
        {
            if let (Some(kc), Some(vc), Some(bt_t), Some(cl_t)) = (
                key_cache.as_ref(),
                value_cache.as_ref(),
                resolve_block_tables(&dev),
                resolve_context_lens(&dev),
            ) {
                if kc.rank() == 5
                    && vc.rank() == 4
                    && !matches!(kc.dtype(), DType::U32 | DType::F8E4M3)
                {
                    let x_vec = kc.dim(4)?;
                    let bt_u32 = if bt_t.dtype() == DType::U32 {
                        bt_t.clone()
                    } else {
                        bt_t.to_dtype(DType::U32)?
                    };
                    let cl_u32 = if cl_t.dtype() == DType::U32 {
                        cl_t.clone()
                    } else {
                        cl_t.to_dtype(DType::U32)?
                    };
                    let q_4d = query.reshape((batch_size, attention_heads, 1, head_size))?;
                    let cfg = hanzo_ml::flash_attn::FlashAttnConfig {
                        scale: sdpa_params.softmax_scale,
                        softcap: sdpa_params.softcap.unwrap_or(0.0),
                        causal_mode: 1,
                        sliding_window: sdpa_params.sliding_window.unwrap_or(0),
                        q_offset_override: 0,
                    };
                    if let Some(out) = hanzo_ml::flash_attn::try_flash_attn_paged(
                        &q_4d,
                        kc,
                        vc,
                        &bt_u32,
                        &cl_u32,
                        key_value_heads,
                        hanzo_ml::flash_attn::KvCacheLayout::EngineStandard5D4D { x_vec },
                        cfg,
                    )? {
                        return out.reshape(query.shape());
                    }
                }
            }
        }

        if head_size > decode_head_size_limit {
            let block_tables = resolve_block_tables(&dev).unwrap();
            let context_lens_t = resolve_context_lens(&dev).unwrap();
            let kv_lens: Vec<usize> = match context_lens_t.dtype() {
                DType::U32 => context_lens_t
                    .to_vec1::<u32>()?
                    .into_iter()
                    .map(|len| len as usize)
                    .collect(),
                DType::I32 => context_lens_t
                    .to_vec1::<i32>()?
                    .into_iter()
                    .map(|len| len as usize)
                    .collect(),
                other => hanzo_ml::bail!("unexpected context_lens dtype {other:?}"),
            };
            let cu_kv = cumulative_seqlens_from_lengths(&kv_lens, query.device())?;
            let (k_gathered, v_gathered) = gather_kv_cache_for_layout(
                key_cache.as_ref().unwrap(),
                value_cache.as_ref().unwrap(),
                self.k_scale.as_ref(),
                self.v_scale.as_ref(),
                block_tables,
                &cu_kv,
                query.dtype(),
            )?;
            let q_4d = query.reshape((batch_size, attention_heads, 1, head_size))?;

            if supports_packed_varlen_sdpa(&query) {
                let cu_q =
                    cumulative_seqlens_from_lengths(&vec![1usize; batch_size], query.device())?;
                let k_4d = k_gathered.unsqueeze(0)?.transpose(1, 2)?;
                let v_4d = v_gathered.unsqueeze(0)?.transpose(1, 2)?;
                let mut cu_q_map = HashMap::new();
                cu_q_map.insert(dev, cu_q);
                let mut cu_kv_map = HashMap::new();
                cu_kv_map.insert(dev, cu_kv);
                let decode_flash_params = FlashParams {
                    max_q: 1,
                    cumulative_seqlens_q: cu_q_map,
                    logical_k: FlashKMeta {
                        max: kv_lens.iter().copied().max().unwrap_or(0) as u32,
                        cumulative_seqlens: cu_kv_map,
                    },
                    sliding_k: None,
                    // decode: the single new token attends all cached keys; no causal masking.
                    causal: false,
                };
                return Sdpa.run_attention(
                    &q_4d,
                    &k_4d,
                    &v_4d,
                    &AttentionMask::None,
                    Some(&decode_flash_params),
                    sdpa_params,
                );
            }

            let k_batched = unpack_gathered_kv(
                &k_gathered,
                &kv_lens,
                key_value_heads,
                head_size,
                query.device(),
            )?;
            let v_batched = unpack_gathered_kv(
                &v_gathered,
                &kv_lens,
                key_value_heads,
                head_size,
                query.device(),
            )?;
            return Sdpa.run_attention(
                &q_4d,
                &k_batched,
                &v_batched,
                &AttentionMask::None,
                None,
                sdpa_params,
            );
        }

        #[cfg(all(feature = "cuda", target_family = "unix"))]
        if attention_backend == AttentionBackendKind::FlashInfer {
            if alibi_slopes.is_some() || sdpa_params.sinks.is_some() {
                hanzo_ml::bail!("FlashInfer paged attention does not support alibi/sinks");
            }
            let use_tensor_cores = FLASHINFER_TENSOR_CORE_DECODE_ENABLED
                && head_size <= FLASHINFER_TENSOR_CORE_DECODE_MAX_HEAD_SIZE
                && query.dtype() != DType::F32;
            let fi_meta =
                input_metadata.flashinfer_decode_metadata(&dev, use_full, use_tensor_cores)?;

            let decoded = flashinfer_decode(
                &query,
                key_cache.as_ref().unwrap(),
                value_cache.as_ref().unwrap(),
                fi_meta.paged_kv_indptr,
                fi_meta.paged_kv_indices,
                fi_meta.paged_kv_last_page_len,
                fi_meta.request_indices,
                fi_meta.kv_tile_indices,
                fi_meta.o_indptr,
                fi_meta.kv_chunk_size,
                fi_meta.block_valid_mask,
                sdpa_params.softmax_scale,
                sdpa_params.sliding_window,
                sdpa_params.softcap,
                use_tensor_cores,
            );
            match decoded {
                Ok(out) => return Ok(out),
                // The standard kernel reads metadata that is only built when it is the chosen
                // backend, so falling back is only possible if this layer also asked for it.
                Err(e) if resolve_block_tables(&dev).is_none() => return Err(e),
                Err(e) => {
                    if !FLASHINFER_DECODE_FELL_BACK.swap(true, Ordering::Relaxed) {
                        tracing::warn!("{e}; using the standard paged-attention decode instead");
                    }
                }
            }
        }

        let res = paged_attention(
            &query,
            self.k_scale.as_ref(),
            self.v_scale.as_ref(),
            key_cache.as_ref().unwrap(),
            value_cache.as_ref().unwrap(),
            resolve_block_tables(&dev).unwrap(),
            resolve_context_lens(&dev).unwrap(),
            alibi_slopes.as_ref(),
            if use_full {
                input_metadata.full_max_context_len.unwrap()
            } else {
                input_metadata.max_context_len.unwrap()
            },
            sdpa_params.softmax_scale,
            sdpa_params.softcap.unwrap_or(1.0f32),
            sdpa_params.sinks.as_ref(),
        )?;

        Ok(res)
    }

    /// Writes `key` and `value` rows `[tokens, kv_heads, head_size]` into `key_cache` and
    /// `value_cache`, one row per entry of the forward's slot mapping (padding entries skipped):
    /// the write [`forward`](Self::forward) makes before it attends, for a caller that attends
    /// over the cache itself.
    pub fn write(
        &self,
        key: &Tensor,
        value: &Tensor,
        key_cache: &Tensor,
        value_cache: &Tensor,
        input_metadata: &PagedAttentionInputMetadata,
    ) -> Result<()> {
        let key_packed;
        let key = if cache_input_is_packed(key)? {
            key
        } else {
            key_packed = key.contiguous()?;
            &key_packed
        };
        let value_packed;
        let value = if cache_input_is_packed(value)? {
            value
        } else {
            value_packed = value.contiguous()?;
            &value_packed
        };
        self.maybe_update_kv_scales(key, value, key_cache)?;
        let slot_mapping =
            resolve_tensor_for_device(&input_metadata.slot_mappings, key.device(), "slot_mapping")?
                .flatten_all()?;
        write_kv_cache(
            key,
            value,
            self.k_scale.as_ref(),
            self.v_scale.as_ref(),
            &mut key_cache.clone(),
            &mut value_cache.clone(),
            &slot_mapping,
        )
    }

    /// Standard paged attention forward: writes key/value to cache, then
    /// runs attention (Sdpa for prompt, paged kernel for decode).
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        query: &Tensor,
        key: &Tensor,
        value: &Tensor,
        attention_mask: &AttentionMask,
        key_cache: Option<Tensor>,
        value_cache: Option<Tensor>,
        input_metadata: &PagedAttentionInputMetadata,
        sdpa_params: &SdpaParams,
        flash_params: Option<&FlashParams>,
    ) -> Result<Tensor> {
        self.forward_impl(
            query,
            key,
            value,
            attention_mask,
            key_cache,
            value_cache,
            input_metadata,
            sdpa_params,
            flash_params,
            true,
        )
    }

    /// Read-only paged attention against a donor layer's cache. Identical to
    /// [`forward`] but never calls `reshape_and_cache`, the donor layer has
    /// already written its K,V.  On prompt the donor's cached K,V are
    /// gathered; on decode the paged-attention kernel reads them directly.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_donor_cache(
        &self,
        query: &Tensor,
        key_cache: &Tensor,
        value_cache: &Tensor,
        attention_mask: &AttentionMask,
        input_metadata: &PagedAttentionInputMetadata,
        sdpa_params: &SdpaParams,
        flash_params: Option<&FlashParams>,
    ) -> Result<Tensor> {
        // key/value are unused (donor's cache already has them), but
        // forward_impl needs tensors for shape queries. Reuse query as
        // a placeholder, reshape_and_cache is skipped so they're never read.
        self.forward_impl(
            query,
            query,
            query,
            attention_mask,
            Some(key_cache.clone()),
            Some(value_cache.clone()),
            input_metadata,
            sdpa_params,
            flash_params,
            false,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_kv_len_uses_max_verify_context_len() -> Result<()> {
        let mut meta = PagedAttentionInputMetadata::dummy(&Device::Cpu)?;
        // Simulate 16 staged speculative tokens at base_len = 8192: [8193..=8208].
        let staged_lens: Vec<usize> = (8193..=8208).collect();
        meta.full_paged_context_lens_cpu = Some(staged_lens.clone());
        meta.full_max_context_len = Some(8208);
        assert_eq!(resolve_decode_kv_len(&meta, true, None), 8208);

        // Even when CPU vector is absent and only device tensor is passed, max() must win over first().
        meta.full_paged_context_lens_cpu = None;
        meta.full_max_context_len = None;
        let staged_u32: Vec<u32> = staged_lens.iter().map(|&v| v as u32).collect();
        let dev_lens = Tensor::from_vec(staged_u32, (16,), &Device::Cpu)?;
        assert_eq!(resolve_decode_kv_len(&meta, true, Some(&dev_lens)), 8208);
        Ok(())
    }

    #[test]
    fn try_paged_lsa_bypasses_concurrent_multi_sequence_batches() -> Result<()> {
        let dev = Device::Cpu;
        let q = Tensor::zeros((2, 4, 1, 16), DType::F32, &dev)?;
        let kc = Tensor::zeros((4, 2, 16, 16), DType::F32, &dev)?;
        let vc = Tensor::zeros((4, 2, 16, 16), DType::F32, &dev)?;
        let bt = Tensor::zeros((2, 4), DType::U32, &dev)?;
        let sdpa_params = SdpaParams {
            n_kv_groups: 2,
            softcap: None,
            softmax_scale: 0.25,
            sliding_window: None,
            sinks: None,
        };
        let out = try_paged_lsa(
            &q,
            &kc,
            &vc,
            None,
            None,
            &bt,
            None,
            8192,
            true,
            &AttentionMask::None,
            None,
            &sdpa_params,
            None,
        )?;
        assert!(out.is_none());
        Ok(())
    }
}
