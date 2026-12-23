// Backend-agnostic asymmetric 2-bit and 4-bit KV-cache quantization (KIVI, arXiv:2402.02750)
// with sliding full-precision residual window, fused paged attention, and GDN layer exemption.
pub mod kivi;

// Backend-agnostic symmetric int8 KV-cache quantization (CPU reference + shared packing
// convention). Always compiled; it is the oracle every backend's int8 kernel is validated
// against.
pub mod quant;

// Production 4-bit (Q4 RHT + group-64 Lloyd-Max) and 3-bit Polar/TurboQuant (Q3 Polar-16 K /
// Polar-128 V) packed KV-cache reference, packing contract, and portable CPU fallback.
pub mod kv_quant;

// Grow-only per-(device, stream) scratch buffer pool for partitioned PagedAttention decode.
pub mod scratch_pool;

// Per-head cache strategy selection (retrieval vs streaming heads) for bounty #52.
pub mod cache_selection;
pub use cache_selection::{
    HeadStrategy, HeadStrategyRegistry, PageStrategyTag, SelectionStats,
};

// Integration of cache strategy tracking with the CUDA paged-attention op
// (compiled only where `cuda` exists: the wrapper calls `crate::paged_attention`).
#[cfg(all(feature = "cuda", target_family = "unix"))]
pub mod cache_integration;
#[cfg(all(feature = "cuda", target_family = "unix"))]
pub use cache_integration::PagedAttentionWithStrategy;

#[cfg(all(feature = "cuda", target_family = "unix"))]
mod cuda;
#[cfg(all(feature = "cuda", target_family = "unix"))]
pub use cuda::*;

#[cfg(feature = "metal")]
mod metal;
#[cfg(feature = "metal")]
pub use metal::*;

#[cfg(feature = "rocm")]
mod rocm;
#[cfg(feature = "rocm")]
pub use rocm::*;

#[cfg(feature = "vulkan")]
mod vulkan;
#[cfg(feature = "vulkan")]
pub use vulkan::*;
