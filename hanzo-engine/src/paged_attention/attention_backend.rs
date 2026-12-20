use hanzo_ml::Tensor;

use crate::pipeline::text_models_inputs_processor::FLASHINFER_DECODE_GROUP_SIZES;

#[cfg(any(
    all(feature = "cuda", target_family = "unix"),
    feature = "metal",
    feature = "rocm",
    feature = "vulkan"
))]
pub const STANDARD_PAGED_ATTENTION_MAX_HEAD_SIZE: usize = 256;
#[cfg(all(feature = "cuda", target_family = "unix"))]
pub const FLASHINFER_PREFILL_MAX_HEAD_SIZE: usize = 256;
#[cfg(any(
    all(feature = "cuda", target_family = "unix"),
    feature = "metal",
    feature = "rocm",
    feature = "vulkan"
))]
pub const FLASHINFER_DECODE_MAX_HEAD_SIZE: usize = 512;
#[cfg(all(feature = "cuda", target_family = "unix"))]
pub const FLASHINFER_TENSOR_CORE_DECODE_ENABLED: bool = false;
#[cfg(all(feature = "cuda", target_family = "unix"))]
pub const FLASHINFER_TENSOR_CORE_DECODE_MAX_HEAD_SIZE: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttentionBackendKind {
    Standard,
    FlashInfer,
}

impl AttentionBackendKind {
    pub fn from_cache(key_cache: &Tensor, value_cache: &Tensor) -> Self {
        // FlashInfer's `reshape_and_cache_flashinfer` only supports f16/bf16/f32;
        // quantized KV caches (`F8E4M3` and packed `U32` Int8/Q4/Q3) must always route
        // through Standard paged attention.
        if matches!(
            key_cache.dtype(),
            hanzo_ml::DType::F8E4M3 | hanzo_ml::DType::U32
        ) || matches!(
            value_cache.dtype(),
            hanzo_ml::DType::F8E4M3 | hanzo_ml::DType::U32
        ) {
            return Self::Standard;
        }
        #[cfg(all(feature = "cuda", target_family = "unix"))]
        {
            if hanzo_paged_attn::is_flashinfer_cache(key_cache, value_cache) {
                return Self::FlashInfer;
            }
        }
        #[cfg(not(all(feature = "cuda", target_family = "unix")))]
        let _ = (key_cache, value_cache);

        Self::Standard
    }
}

#[cfg(test)]
mod fp8_backend_tests {
    use super::AttentionBackendKind;
    use hanzo_ml::{DType, Device, Tensor};

    #[test]
    fn fp8_kv_cache_routes_to_standard_backend() {
        let k = Tensor::zeros((2, 4, 16, 64), DType::F8E4M3, &Device::Cpu).unwrap();
        let v = Tensor::zeros((2, 4, 16, 64), DType::F8E4M3, &Device::Cpu).unwrap();
        assert_eq!(
            AttentionBackendKind::from_cache(&k, &v),
            AttentionBackendKind::Standard
        );
    }
}

#[derive(Clone, Copy, Debug)]
pub struct AttentionLayerSpec {
    pub q_heads: usize,
    pub kv_heads: usize,
    pub k_head_dim: usize,
    pub v_head_dim: usize,
}

pub trait AttentionBackend {
    fn kind(&self) -> AttentionBackendKind;
    fn supports_layer(&self, spec: AttentionLayerSpec) -> bool;
}

pub struct FlashInferAttentionBackend;

impl AttentionBackend for FlashInferAttentionBackend {
    fn kind(&self) -> AttentionBackendKind {
        AttentionBackendKind::FlashInfer
    }

    fn supports_layer(&self, spec: AttentionLayerSpec) -> bool {
        if !cfg!(feature = "cuda") || !crate::perf_flags::flashinfer_decode_enabled() {
            return false;
        }
        spec.k_head_dim == spec.v_head_dim
            && matches!(spec.k_head_dim, 64 | 128 | 256 | 512)
            && decode_group_supported(spec.q_heads, spec.kv_heads)
    }
}

fn decode_group_supported(q_heads: usize, kv_heads: usize) -> bool {
    kv_heads != 0
        && q_heads.is_multiple_of(kv_heads)
        && FLASHINFER_DECODE_GROUP_SIZES.contains(&(q_heads / kv_heads))
}

#[cfg(test)]
mod tests {
    use super::decode_group_supported;

    #[test]
    fn decode_groups_match_the_kernel_instantiations() {
        for group in [1, 2, 3, 4, 6, 8] {
            assert!(decode_group_supported(group * 2, 2), "group {group}");
        }
        for group in [5, 7, 9, 16] {
            assert!(!decode_group_supported(group * 2, 2), "group {group}");
        }
        assert!(!decode_group_supported(24, 5));
        assert!(!decode_group_supported(24, 0));
    }
}
