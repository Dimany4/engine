use std::{
    str::FromStr,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Mutex, MutexGuard,
    },
};

use hanzo_ml::{DType, Device, Result, Tensor};
use serde::{Deserialize, Serialize};

use super::config::{KvCacheLayout, ModelConfigLike};

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Default)]
#[cfg_attr(feature = "pyo3_macros", pyo3::pyclass(eq, eq_int))]
pub enum PagedCacheType {
    #[default]
    Auto,
    F8E4M3,
    /// Symmetric per-token int8 KV cache (KIVI / KVQuant). Codes + a co-located per-token f32
    /// scale are packed 4-per-u32, so the storage dtype is `U32` (Vulkan has no 1-byte tensor);
    /// the packed layout is built by `calculate_{key,value}_block_shape`. See
    /// `hanzo_paged_attn::quant` for the reference/oracle and the Vulkan `*_q8` kernels.
    Int8,
    /// 4-bit RHT + group-64 Lloyd-Max KV cache (`5.31 GiB` per 1M tokens on Zen 7: `1.88x` vs FP8,
    /// `3.76x` vs BF16). Packed 8 nibbles/`u32` + packed `f16` group scales into `DType::U32`
    /// (`key_cache` trailing dim `2`, `value_cache` trailing dim `wpt`).
    Q4,
    /// 3-bit Polar/TurboQuant asymmetric KV cache (`K = Polar-16` 2.0 bpe, `V = Polar-128` 3.5 bpe;
    /// `3.59 GiB` per 1M tokens on Zen 7: `2.78x` vs FP8, `5.57x` vs BF16). Packed into
    /// `DType::U32` (`key_cache` trailing dim `1` with `k_wpt != v_wpt`).
    Q3,
}

impl PagedCacheType {
    pub fn to_dtype(&self, act_dtype: DType) -> DType {
        match self {
            PagedCacheType::F8E4M3 => DType::F8E4M3,
            // Packed quantized KV caches store codes + scales in `DType::U32` with
            // format-specific shapes (`Int8`, `Q4`, `Q3`).
            PagedCacheType::Int8 | PagedCacheType::Q4 | PagedCacheType::Q3 => DType::U32,
            PagedCacheType::Auto => act_dtype,
        }
    }

    pub fn is_packed_quant(self) -> bool {
        matches!(self, Self::Int8 | Self::Q4 | Self::Q3)
    }

    /// Exact KV-cache storage bytes per token for a single cached layer entry.
    pub fn bytes_per_token_for_layer(
        self,
        model_config: &dyn ModelConfigLike,
        act_dtype: DType,
        layer_idx: usize,
    ) -> usize {
        match self {
            Self::Auto => {
                model_config.kv_cache_elements_per_token_for_layer(layer_idx)
                    * act_dtype.size_in_bytes()
            }
            Self::F8E4M3 => model_config.kv_cache_elements_per_token_for_layer(layer_idx),
            Self::Int8 | Self::Q4 | Self::Q3 => match model_config.kv_cache_layout_for_layer(layer_idx)
            {
                KvCacheLayout::Mla {
                    kv_lora_rank,
                    kpe_head_dim,
                } => (kv_lora_rank + kpe_head_dim) * act_dtype.size_in_bytes(),
                KvCacheLayout::Standard
                | KvCacheLayout::StandardNoFlashInfer
                | KvCacheLayout::FlashInferHnd => {
                    let spec = model_config.attention_layer_spec(layer_idx);
                    let (k_words, v_words) = match self {
                        Self::Int8 => (
                            hanzo_paged_attn::quant::words_per_token(spec.k_head_dim),
                            hanzo_paged_attn::quant::words_per_token(spec.v_head_dim),
                        ),
                        Self::Q4 => (
                            hanzo_paged_attn::kv_quant::q4_words_per_token(spec.k_head_dim),
                            hanzo_paged_attn::kv_quant::q4_words_per_token(spec.v_head_dim),
                        ),
                        Self::Q3 => (
                            hanzo_paged_attn::kv_quant::q3_key_words_per_token(spec.k_head_dim),
                            hanzo_paged_attn::kv_quant::q3_value_words_per_token(spec.v_head_dim),
                        ),
                        _ => unreachable!(),
                    };
                    spec.kv_heads * (k_words + v_words) * std::mem::size_of::<u32>()
                }
            },
        }
    }

    /// Exact KV-cache storage bytes per token across all cached layers of `model_config`.
    pub fn bytes_per_token(
        self,
        model_config: &dyn ModelConfigLike,
        act_dtype: DType,
    ) -> usize {
        model_config
            .kv_layers()
            .into_iter()
            .map(|layer_idx| self.bytes_per_token_for_layer(model_config, act_dtype, layer_idx))
            .sum()
    }
}

impl FromStr for PagedCacheType {
    type Err = String;
    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "f8e4m3" | "fp8" => Ok(Self::F8E4M3),
            "int8" | "q8" => Ok(Self::Int8),
            "q4" | "int4" => Ok(Self::Q4),
            "q3" | "turboquant" | "polar" => Ok(Self::Q3),
            other => Err(format!(
                "Unexpected `PagedCacheType`, got `{other}` but expected `auto`, `fp8`/`f8e4m3`, `int8`, `q4`/`int4`, or `q3`/`turboquant`/`polar`."
            )),
        }
    }
}

#[derive(Clone, Debug)]
pub struct CacheConfig {
    pub block_size: usize,
    pub num_gpu_blocks: usize,
    pub cache_type: PagedCacheType,
}

pub type KVCache = (Tensor, Tensor);

#[derive(Clone, Debug)]
enum LazyLayerShape {
    Standard {
        key: (usize, usize, usize, usize),
        value: (usize, usize, usize),
    },
    FlashInferHnd {
        shape: (usize, usize, usize),
    },
    Mla {
        kv_lora_rank: usize,
        kpe_head_dim: usize,
    },
}

#[derive(Clone, Debug)]
struct LazyLayerSpec {
    pass: usize,
    device: Device,
    dtype: DType,
    num_gpu_blocks: usize,
    block_size: usize,
    shape: LazyLayerShape,
    allocated: bool,
}

pub struct CacheEngine {
    gpu_cache: Arc<Mutex<Vec<KVCache>>>,
    layer_specs: Arc<Mutex<Vec<LazyLayerSpec>>>,
    /// Number of passes (1-based count: `1` = pass 0 allocated, `k` = passes `0..k` allocated)
    /// already backed by real device storage. Checked lock-free on every forward.
    materialized_passes: Arc<AtomicUsize>,
}

impl CacheEngine {
    pub fn new(
        model_config: &dyn ModelConfigLike,
        cache_config: &CacheConfig,
        dtype: DType,
        device: &Device,
        layer_devices: Vec<Option<Device>>,
    ) -> Result<Self> {
        let dtype = cache_config.cache_type.to_dtype(dtype);
        let (gpu_cache, layer_specs) = Self::allocate_gpu_cache(
            model_config,
            cache_config,
            dtype,
            device,
            layer_devices,
        )?;
        let has_lazy = layer_specs.iter().any(|s| !s.allocated);
        let materialized_passes = if has_lazy { 1 } else { usize::MAX };
        Ok(Self {
            gpu_cache: Arc::new(Mutex::new(gpu_cache)),
            layer_specs: Arc::new(Mutex::new(layer_specs)),
            materialized_passes: Arc::new(AtomicUsize::new(materialized_passes)),
        })
    }

    /// Ensure paged KV blocks for passes `0..passes` are allocated on their target devices.
    /// Lock-free no-op on the hot path (`passes <= materialized_passes`, including `passes == 1`
    /// and all non-looped models).
    pub fn ensure_passes(&self, passes: usize) -> Result<()> {
        let needed = passes.max(1);
        if needed <= self.materialized_passes.load(Ordering::Acquire) {
            return Ok(());
        }
        let mut specs = self
            .layer_specs
            .lock()
            .expect("KV layer specs mutex was poisoned");
        let mut cache = self.gpu_cache.lock().expect("KV cache mutex was poisoned");
        let mut newly_allocated = 0usize;
        for (entry, spec) in cache.iter_mut().zip(specs.iter_mut()) {
            if !spec.allocated && spec.pass < needed {
                *entry = Self::allocate_layer(spec)?;
                spec.allocated = true;
                newly_allocated += 1;
            }
        }
        if newly_allocated > 0 {
            tracing::info!(
                "PagedAttention: lazily materialized {newly_allocated} KV entries for passes=1..={needed}"
            );
        }
        let next_floor = if specs.iter().all(|s| s.allocated) {
            usize::MAX
        } else {
            needed
        };
        self.materialized_passes
            .fetch_max(next_floor, Ordering::Release);
        Ok(())
    }

    /// Total device bytes currently allocated across materialized paged KV entries.
    pub fn allocated_bytes(&self) -> usize {
        self.gpu_cache
            .lock()
            .expect("KV cache mutex was poisoned")
            .iter()
            .map(|(k, v)| {
                k.elem_count() * k.dtype().size_in_bytes()
                    + v.elem_count() * v.dtype().size_in_bytes()
            })
            .sum()
    }

    pub fn get_kv_cache(&self) -> MutexGuard<'_, Vec<KVCache>> {
        // Use blocking lock instead of busy-wait spin loop to avoid CPU waste
        // and potential thread starvation issues
        self.gpu_cache.lock().expect("KV cache mutex was poisoned")
    }

    /// FlashInfer HND only supports unquantized BF16/F16/F32 on CUDA; quantized KV caches
    /// (`F8E4M3` / Int8 `U32`) and non-CUDA devices route through Standard 5D/4D layout.
    fn resolve_kv_cache_layout(
        requested: KvCacheLayout,
        is_cuda: bool,
        dtype: DType,
    ) -> KvCacheLayout {
        if matches!(requested, KvCacheLayout::FlashInferHnd)
            && (!is_cuda || matches!(dtype, DType::F8E4M3 | DType::U32))
        {
            KvCacheLayout::Standard
        } else {
            requested
        }
    }

    fn allocate_layer(spec: &LazyLayerSpec) -> Result<KVCache> {
        let device = &spec.device;
        let dtype = spec.dtype;
        let num_gpu_blocks = spec.num_gpu_blocks;
        let block_size = spec.block_size;
        match spec.shape {
            LazyLayerShape::Standard {
                key: key_block_shape,
                value: value_block_shape,
            } => {
                #[allow(unused)]
                let key_blocks = if let Device::Metal(dev) = device {
                    #[cfg(feature = "metal")]
                    {
                        use hanzo_ml::{MetalStorage, Shape, Storage};

                        let elem_count = num_gpu_blocks
                            * key_block_shape.0
                            * key_block_shape.1
                            * key_block_shape.2
                            * key_block_shape.3;
                        let buffer = dev.new_private_buffer(elem_count, dtype, "k_cache")?;
                        let storage = Storage::Metal(MetalStorage::new(
                            buffer,
                            dev.clone(),
                            elem_count,
                            dtype,
                        ));
                        Tensor::from((
                            storage,
                            Shape::from_dims(&[
                                num_gpu_blocks,
                                key_block_shape.0,
                                key_block_shape.1,
                                key_block_shape.2,
                                key_block_shape.3,
                            ]),
                        ))
                    }

                    #[cfg(not(feature = "metal"))]
                    {
                        unreachable!()
                    }
                } else {
                    unsafe {
                        Tensor::empty(
                            (
                                num_gpu_blocks,
                                key_block_shape.0,
                                key_block_shape.1,
                                key_block_shape.2,
                                key_block_shape.3,
                            ),
                            dtype,
                            device,
                        )?
                    }
                };
                #[allow(unused)]
                let value_blocks = if let Device::Metal(dev) = device {
                    #[cfg(feature = "metal")]
                    {
                        use hanzo_ml::{MetalStorage, Shape, Storage};

                        let elem_count = num_gpu_blocks
                            * value_block_shape.0
                            * value_block_shape.1
                            * value_block_shape.2;
                        let buffer = dev.new_private_buffer(elem_count, dtype, "v_cache")?;
                        let storage = Storage::Metal(MetalStorage::new(
                            buffer,
                            dev.clone(),
                            elem_count,
                            dtype,
                        ));
                        Tensor::from((
                            storage,
                            Shape::from_dims(&[
                                num_gpu_blocks,
                                value_block_shape.0,
                                value_block_shape.1,
                                value_block_shape.2,
                            ]),
                        ))
                    }

                    #[cfg(not(feature = "metal"))]
                    {
                        unreachable!()
                    }
                } else {
                    unsafe {
                        Tensor::empty(
                            (
                                num_gpu_blocks,
                                value_block_shape.0,
                                value_block_shape.1,
                                value_block_shape.2,
                            ),
                            dtype,
                            device,
                        )?
                    }
                };
                Ok((key_blocks, value_blocks))
            }
            LazyLayerShape::FlashInferHnd {
                shape: key_block_shape,
            } => {
                #[allow(unused)]
                let key_blocks = if let Device::Metal(dev) = device {
                    #[cfg(feature = "metal")]
                    {
                        use hanzo_ml::{MetalStorage, Shape, Storage};

                        let elem_count = num_gpu_blocks
                            * key_block_shape.0
                            * key_block_shape.1
                            * key_block_shape.2;
                        let buffer = dev.new_private_buffer(elem_count, dtype, "k_cache")?;
                        let storage = Storage::Metal(MetalStorage::new(
                            buffer,
                            dev.clone(),
                            elem_count,
                            dtype,
                        ));
                        Tensor::from((
                            storage,
                            Shape::from_dims(&[
                                num_gpu_blocks,
                                key_block_shape.0,
                                key_block_shape.1,
                                key_block_shape.2,
                            ]),
                        ))
                    }

                    #[cfg(not(feature = "metal"))]
                    {
                        unreachable!()
                    }
                } else {
                    unsafe {
                        Tensor::empty(
                            (
                                num_gpu_blocks,
                                key_block_shape.0,
                                key_block_shape.1,
                                key_block_shape.2,
                            ),
                            dtype,
                            device,
                        )?
                    }
                };
                let value_blocks = unsafe {
                    Tensor::empty(
                        (
                            num_gpu_blocks,
                            key_block_shape.0,
                            key_block_shape.1,
                            key_block_shape.2,
                        ),
                        dtype,
                        device,
                    )?
                };
                Ok((key_blocks, value_blocks))
            }
            LazyLayerShape::Mla {
                kv_lora_rank,
                kpe_head_dim,
            } => {
                #[allow(unused)]
                let key_blocks = if let Device::Metal(dev) = device {
                    #[cfg(feature = "metal")]
                    {
                        use hanzo_ml::{MetalStorage, Shape, Storage};

                        let elem_count = num_gpu_blocks * block_size * kv_lora_rank;
                        let buffer = dev.new_private_buffer(elem_count, dtype, "k_cache")?;
                        let storage = Storage::Metal(MetalStorage::new(
                            buffer,
                            dev.clone(),
                            elem_count,
                            dtype,
                        ));
                        Tensor::from((
                            storage,
                            Shape::from_dims(&[num_gpu_blocks, block_size, kv_lora_rank]),
                        ))
                    }

                    #[cfg(not(feature = "metal"))]
                    {
                        unreachable!()
                    }
                } else {
                    unsafe {
                        Tensor::empty((num_gpu_blocks, block_size, kv_lora_rank), dtype, device)?
                    }
                };
                #[allow(unused)]
                let value_blocks = if let Device::Metal(dev) = device {
                    #[cfg(feature = "metal")]
                    {
                        use hanzo_ml::{MetalStorage, Shape, Storage};

                        let elem_count = num_gpu_blocks * block_size * kpe_head_dim;
                        let buffer = dev.new_private_buffer(elem_count, dtype, "v_cache")?;
                        let storage = Storage::Metal(MetalStorage::new(
                            buffer,
                            dev.clone(),
                            elem_count,
                            dtype,
                        ));
                        Tensor::from((
                            storage,
                            Shape::from_dims(&[num_gpu_blocks, block_size, kpe_head_dim]),
                        ))
                    }

                    #[cfg(not(feature = "metal"))]
                    {
                        unreachable!()
                    }
                } else {
                    unsafe {
                        Tensor::empty((num_gpu_blocks, block_size, kpe_head_dim), dtype, device)?
                    }
                };
                Ok((key_blocks, value_blocks))
            }
        }
    }

    fn allocate_gpu_cache(
        model_config: &dyn ModelConfigLike,
        cache_config: &CacheConfig,
        dtype: DType,
        device: &Device,
        layer_devices: Vec<Option<Device>>,
    ) -> Result<(Vec<KVCache>, Vec<LazyLayerSpec>)> {
        let mut gpu_cache = Vec::new();
        let mut layer_specs = Vec::new();

        // One K/V pair per cached layer, on the device of the layer that reads it: for a hybrid
        // only the attention layers are here, and they reach their pair by its position in this
        // list. Higher recurrence passes (`kv_layer_pass > 0`) start as zero-byte placeholders
        // and materialize on the first forward requesting that pass.
        for layer_idx in model_config.kv_layers() {
            let layer_device = Self::device_for(model_config, &layer_devices, device, layer_idx);
            let requested_kv_cache_layout = model_config.kv_cache_layout_for_layer(layer_idx);
            let kv_cache_layout = Self::resolve_kv_cache_layout(
                requested_kv_cache_layout,
                layer_device.is_cuda(),
                dtype,
            );
            let shape = match kv_cache_layout {
                KvCacheLayout::Standard | KvCacheLayout::StandardNoFlashInfer => {
                    LazyLayerShape::Standard {
                        key: Self::calculate_key_block_shape(
                            model_config,
                            dtype,
                            cache_config.cache_type,
                            cache_config.block_size,
                            layer_idx,
                        ),
                        value: Self::calculate_value_block_shape(
                            model_config,
                            dtype,
                            cache_config.cache_type,
                            cache_config.block_size,
                            layer_idx,
                        ),
                    }
                }
                KvCacheLayout::FlashInferHnd => LazyLayerShape::FlashInferHnd {
                    shape: Self::calculate_flashinfer_block_shape(
                        model_config,
                        cache_config.block_size,
                        layer_idx,
                    ),
                },
                KvCacheLayout::Mla {
                    kv_lora_rank,
                    kpe_head_dim,
                } => LazyLayerShape::Mla {
                    kv_lora_rank,
                    kpe_head_dim,
                },
            };
            let pass = model_config.kv_layer_pass(layer_idx);
            let mut spec = LazyLayerSpec {
                pass,
                device: layer_device.clone(),
                dtype,
                num_gpu_blocks: cache_config.num_gpu_blocks,
                block_size: cache_config.block_size,
                shape,
                allocated: false,
            };
            let kv = if pass == 0 {
                let pair = Self::allocate_layer(&spec)?;
                spec.allocated = true;
                pair
            } else {
                (
                    Tensor::zeros((0,), dtype, &Device::Cpu)?,
                    Tensor::zeros((0,), dtype, &Device::Cpu)?,
                )
            };
            gpu_cache.push(kv);
            layer_specs.push(spec);
        }
        Ok((gpu_cache, layer_specs))
    }

    /// The device for cache entry `layer_idx`: that of the decoder layer reading it
    /// ([`ModelConfigLike::kv_reader`]), or the base device when no decoder layer reads it or the
    /// map does not place that layer.
    fn device_for<'a>(
        model_config: &dyn ModelConfigLike,
        layer_devices: &'a [Option<Device>],
        device: &'a Device,
        layer_idx: usize,
    ) -> &'a Device {
        model_config
            .kv_reader(layer_idx)
            .and_then(|reader| layer_devices.get(reader))
            .and_then(Option::as_ref)
            .unwrap_or(device)
    }

    fn calculate_key_block_shape(
        model_config: &dyn ModelConfigLike,
        dtype: DType,
        cache_type: PagedCacheType,
        block_size: usize,
        layer_idx: usize,
    ) -> (usize, usize, usize, usize) {
        let num_kv_heads = model_config.num_kv_heads_for_layer(layer_idx);
        let head_dim = model_config.k_head_dim_for_layer(layer_idx);
        if dtype == DType::U32 {
            match cache_type {
                PagedCacheType::Q4 => {
                    // Q4 RHT + group-64 Lloyd-Max: [num_kv_heads, block_size, wpt/2, 2] u32.
                    // Trailing dim `2` uniquely distinguishes Q4 from Int8 and Q3 with zero padding.
                    let wpt = hanzo_paged_attn::kv_quant::q4_words_per_token(head_dim);
                    return (num_kv_heads, block_size, wpt / 2, 2);
                }
                PagedCacheType::Q3 => {
                    // Q3 Polar/TurboQuant Key (Polar-16, 2.0 bpe): [num_kv_heads, block_size, k_wpt, 1] u32.
                    let k_wpt = hanzo_paged_attn::kv_quant::q3_key_words_per_token(head_dim);
                    return (num_kv_heads, block_size, k_wpt, 1);
                }
                _ => {
                    // Int8-packed key cache, token-major: [num_kv_heads, block_size, head_dim/4 + 1, 1] u32.
                    let wpt = head_dim / 4 + 1;
                    return (num_kv_heads, block_size, wpt, 1);
                }
            }
        }
        let element_size = dtype.size_in_bytes();
        let x = 16 / element_size;
        (num_kv_heads, head_dim / x, block_size, x)
    }

    fn calculate_value_block_shape(
        model_config: &dyn ModelConfigLike,
        dtype: DType,
        cache_type: PagedCacheType,
        block_size: usize,
        layer_idx: usize,
    ) -> (usize, usize, usize) {
        let num_kv_heads = model_config.num_kv_heads_for_layer(layer_idx);
        let head_dim = model_config.v_head_dim_for_layer(layer_idx);
        if dtype == DType::U32 {
            match cache_type {
                PagedCacheType::Q4 => {
                    let wpt = hanzo_paged_attn::kv_quant::q4_words_per_token(head_dim);
                    return (num_kv_heads, block_size, wpt);
                }
                PagedCacheType::Q3 => {
                    // Q3 Polar/TurboQuant Value (Polar-128, 3.5 bpe): [num_kv_heads, block_size, v_wpt] u32.
                    let v_wpt = hanzo_paged_attn::kv_quant::q3_value_words_per_token(head_dim);
                    return (num_kv_heads, block_size, v_wpt);
                }
                _ => {
                    let wpt = head_dim / 4 + 1;
                    return (num_kv_heads, block_size, wpt);
                }
            }
        }
        (num_kv_heads, head_dim, block_size)
    }

    fn calculate_flashinfer_block_shape(
        model_config: &dyn ModelConfigLike,
        block_size: usize,
        layer_idx: usize,
    ) -> (usize, usize, usize) {
        (
            model_config.num_kv_heads_for_layer(layer_idx),
            block_size,
            model_config.k_head_dim_for_layer(layer_idx),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::paged_attention::tests::Indexed;
    use crate::paged_attention::{KvLayers, ModelConfigMetadata};

    #[test]
    fn entries_live_with_the_layer_that_reads_them() {
        let layer_devices = vec![Some(Device::Cpu); Indexed.num_layers()];
        let base = Device::Cpu;
        let at = |config: &dyn ModelConfigLike, layer_idx| {
            CacheEngine::device_for(config, &layer_devices, &base, layer_idx)
        };
        let mapped = |layer: usize| layer_devices[layer].as_ref().unwrap();

        // An attention layer and its index cache past the decoder depth share that layer's device.
        assert!(std::ptr::eq(at(&Indexed, 3), mapped(3)));
        assert!(std::ptr::eq(at(&Indexed, 48 + 3), mapped(3)));
        assert!(std::ptr::eq(at(&Indexed, 48 + 47), mapped(47)));

        // By default an entry past the depth, a proposer head, has no reader: the base device.
        let head = KvLayers::new(
            ModelConfigMetadata {
                max_seq_len: 4096,
                num_layers: 48,
                hidden_size: 2560,
                num_kv_heads: 2,
                num_attn_heads: 24,
                sliding_window: None,
                k_head_dim: 256,
                v_head_dim: 256,
                kv_cache_layout: KvCacheLayout::Standard,
            },
            vec![3, 7, 48],
        );
        assert!(std::ptr::eq(at(&head, 7), mapped(7)));
        assert!(std::ptr::eq(at(&head, 48), &base));

        // A reader the device map does not place falls back to the base device too.
        assert!(std::ptr::eq(
            CacheEngine::device_for(&Indexed, &layer_devices[..3], &base, 48 + 3),
            &base
        ));
    }

    #[test]
    fn quantized_kv_cache_falls_back_from_flashinfer_hnd_to_standard() {
        assert_eq!(
            CacheEngine::resolve_kv_cache_layout(KvCacheLayout::FlashInferHnd, true, DType::F8E4M3),
            KvCacheLayout::Standard
        );
        assert_eq!(
            CacheEngine::resolve_kv_cache_layout(KvCacheLayout::FlashInferHnd, true, DType::U32),
            KvCacheLayout::Standard
        );
        assert_eq!(
            CacheEngine::resolve_kv_cache_layout(KvCacheLayout::FlashInferHnd, true, DType::BF16),
            KvCacheLayout::FlashInferHnd
        );
        assert_eq!(
            CacheEngine::resolve_kv_cache_layout(KvCacheLayout::FlashInferHnd, false, DType::BF16),
            KvCacheLayout::Standard
        );
    }
}
