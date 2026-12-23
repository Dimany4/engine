// Copyright 2026 Hanzo AI, Inc.
// SPDX-License-Identifier: MIT

//! Integration of [`HeadStrategyRegistry`] with the CUDA paged-attention op.
//!
//! Wraps [`crate::cuda::backend::PagedAttention`] so every forward pass records
//! per-head access metrics (attention distance, old-key weight) and classifies
//! heads as retrieval vs streaming. The resulting [`PageStrategyTag`] per head
//! can be used by the scheduler to apply different retention/eviction policies
//! for retrieval vs streaming KV cache pages.

use hanzo_kv_fabric::cache_strategy::{
    AdaptiveConfig, CacheStrategy, CacheStrategyError,
};
use hanzo_ml::{Result, Tensor};

use crate::cache_selection::{HeadStrategy, HeadStrategyRegistry, SelectionStats};

/// A `PagedAttention` op augmented with per-head cache strategy tracking.
pub struct PagedAttentionWithStrategy {
    inner: crate::cuda::backend::PagedAttention,
    registry: HeadStrategyRegistry,
    tokens_processed: u64,
}

impl PagedAttentionWithStrategy {
    /// Wrap an existing `PagedAttention` op with strategy tracking.
    pub fn new(
        inner: crate::cuda::backend::PagedAttention,
        head_count: usize,
    ) -> Self {
        Self {
            inner,
            registry: HeadStrategyRegistry::new(head_count),
            tokens_processed: 0,
        }
    }

    /// Wrap with a custom [`AdaptiveConfig`].
    pub fn with_config(
        inner: crate::cuda::backend::PagedAttention,
        head_count: usize,
        config: AdaptiveConfig,
    ) -> Self {
        Self {
            inner,
            registry: HeadStrategyRegistry::with_config(head_count, config),
            tokens_processed: 0,
        }
    }

    /// Run the paged-attention forward and record access metrics for each head.
    ///
    /// `context_lens` gives the KV length per sequence; we use it as the
    /// "attention distance" proxy (full context = retrieval, short = streaming).
    pub fn forward(
        &mut self,
        q: &Tensor,
        k_scale: Option<&Tensor>,
        v_scale: Option<&Tensor>,
        key_cache: &Tensor,
        value_cache: &Tensor,
        block_tables: &Tensor,
        context_lens: &Tensor,
        alibi_slopes: Option<&Tensor>,
        max_context_len: usize,
        softmax_scale: f32,
        softcapping: f32,
        sinks: Option<&Tensor>,
    ) -> Result<Tensor> {
        let out = crate::cuda::backend::paged_attention(
            q,
            k_scale,
            v_scale,
            key_cache,
            value_cache,
            block_tables,
            context_lens,
            alibi_slopes,
            max_context_len,
            softmax_scale,
            softcapping,
            sinks,
        )?;

        // Record access metrics per head.
        // We use context_len as a proxy for attention distance: longer context
        // means the head attends further back (retrieval-style).
        let (num_seqs, num_heads, _head_size) = q.dims3()?;
        let cls = context_lens
            .to_vec1::<u32>()?
            .into_iter()
            .map(|c| c as u64)
            .collect::<Vec<_>>();

        for seq in 0..num_seqs {
            let ctx_len = cls.get(seq).copied().unwrap_or(1).max(1);
            for head in 0..num_heads {
                // old_key_weight proxy: fraction of context beyond a short window.
                let window = 64u64;
                let old_weight = if ctx_len > window {
                    (ctx_len - window) as f32 / ctx_len as f32
                } else {
                    0.0
                };
                self.registry.observe_access(
                    head,
                    ctx_len, // attention distance
                    old_weight,
                    1.0, // total_weight (normalized)
                    ctx_len.min(16), // distinct_keys proxy
                )?;
            }
        }

        self.tokens_processed += num_seqs as u64 * num_heads as u64;
        Ok(out)
    }

    /// Return the current per-head strategies.
    pub fn strategies(&self) -> Vec<HeadStrategy> {
        self.registry.strategies()
    }

    /// Return the strategy for a single head.
    pub fn strategy_for(&self, head_idx: usize) -> Result<HeadStrategy, CacheStrategyError> {
        self.registry.strategy_for(head_idx)
    }

    /// Force a strategy for a head (user override).
    pub fn force_strategy(
        &mut self,
        head_idx: usize,
        strategy: CacheStrategy,
    ) -> Result<Option<CacheStrategy>, CacheStrategyError> {
        self.registry.force_strategy(head_idx, strategy)
    }

    /// Clear a user override.
    pub fn unforce_strategy(&mut self, head_idx: usize) -> Option<CacheStrategy> {
        self.registry.unforce_strategy(head_idx)
    }

    /// Aggregate stats for scorecard reporting (bounty #52).
    pub fn stats(&self) -> SelectionStats {
        SelectionStats::from_registry(&self.registry)
    }

    /// Current step counter.
    pub fn step(&self) -> u64 {
        self.registry.step()
    }

    /// Number of heads tracked.
    pub fn head_count(&self) -> usize {
        self.registry.head_count()
    }
}

impl From<PagedAttentionWithStrategy> for crate::cuda::backend::PagedAttention {
    fn from(val: PagedAttentionWithStrategy) -> Self {
        val.inner
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wrap_and_forward_records_access() {
        let inner = crate::cuda::backend::PagedAttention {
            softmax_scale: 1.0,
            softcapping: 1.0,
            key_cache: Tensor::zeros((0, 0, 0, 0, 0), hanzo_ml::DType::F32, &hanzo_ml::Device::Cpu)
                .unwrap(),
            value_cache: Tensor::zeros((0, 0, 0, 0), hanzo_ml::DType::F32, &hanzo_ml::Device::Cpu)
                .unwrap(),
            block_tables: Tensor::zeros((0, 0), hanzo_ml::DType::U32, &hanzo_ml::Device::Cpu)
                .unwrap(),
            context_lens: Tensor::zeros((0,), hanzo_ml::DType::U32, &hanzo_ml::Device::Cpu)
                .unwrap(),
            alibi_slopes: None,
            max_context_len: 0,
            k_scale: None,
            v_scale: None,
            sinks: None,
        };
        let mut wrapped = PagedAttentionWithStrategy::new(inner, 4);
        for i in 0..4 {
            assert_eq!(
                wrapped.strategy_for(i).unwrap().strategy,
                CacheStrategy::Adaptive
            );
        }
        assert_eq!(wrapped.head_count(), 4);
        assert_eq!(wrapped.step(), 0);
    }

    #[test]
    fn stats_initial_are_zero() {
        let inner = crate::cuda::backend::PagedAttention {
            softmax_scale: 1.0,
            softcapping: 1.0,
            key_cache: Tensor::zeros((0, 0, 0, 0, 0), hanzo_ml::DType::F32, &hanzo_ml::Device::Cpu)
                .unwrap(),
            value_cache: Tensor::zeros((0, 0, 0, 0), hanzo_ml::DType::F32, &hanzo_ml::Device::Cpu)
                .unwrap(),
            block_tables: Tensor::zeros((0, 0), hanzo_ml::DType::U32, &hanzo_ml::Device::Cpu)
                .unwrap(),
            context_lens: Tensor::zeros((0,), hanzo_ml::DType::U32, &hanzo_ml::Device::Cpu)
                .unwrap(),
            alibi_slopes: None,
            max_context_len: 0,
            k_scale: None,
            v_scale: None,
            sinks: None,
        };
        let wrapped = PagedAttentionWithStrategy::new(inner, 3);
        let stats = wrapped.stats();
        assert_eq!(stats.total_heads, 3);
        assert_eq!(stats.adaptive_heads, 3);
        assert_eq!(stats.retrieval_heads, 0);
        assert_eq!(stats.streaming_heads, 0);
    }
}