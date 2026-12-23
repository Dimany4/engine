// Copyright 2026 Hanzo AI, Inc.
// SPDX-License-Identifier: MIT

//! Integration of [`HeadStrategyRegistry`] with the CUDA paged-attention op.
//!
//! [`PagedAttentionWithStrategy`] runs the canonical `paged_attention` op and
//! records per-head access telemetry after every forward pass, classifying
//! heads as retrieval vs streaming. The decision is advisory: a scheduler may
//! query [`HeadStrategyRegistry::should_drop_old_keys`] (via [`Self::strategies`])
//! to apply different retention/eviction policies, but this wrapper moves no
//! KV tensors itself.
//!
//! NOTE (bounty #52): the telemetry here uses `context_lens` as an
//! attention-distance proxy and a uniform old-key-weight proxy; it is NOT
//! derived from real attention weights. The pre-registered evaluation in
//! `docs/research/hip-1346-cache-selection-52/` shows this proxy produces
//! false-streaming on sink+local heads, so the result is NEGATIVE / not safe
//! as a universal transformation until a model-specific offline calibration
//! and a real-attention-weight probe land.

use hanzo_kv_fabric::cache_strategy::{AdaptiveConfig, CacheStrategy, CacheStrategyError};
use hanzo_ml::{Result, Tensor};

use crate::cache_selection::{HeadStrategy, HeadStrategyRegistry, SelectionStats};

/// Paged-attention op augmented with per-head cache strategy tracking.
pub struct PagedAttentionWithStrategy {
    registry: HeadStrategyRegistry,
    tokens_processed: u64,
}

impl PagedAttentionWithStrategy {
    /// Wrap paged attention with strategy tracking for `head_count` heads.
    pub fn new(head_count: usize) -> Self {
        Self {
            registry: HeadStrategyRegistry::new(head_count),
            tokens_processed: 0,
        }
    }

    /// Wrap with a custom [`AdaptiveConfig`].
    pub fn with_config(head_count: usize, config: AdaptiveConfig) -> Self {
        Self {
            registry: HeadStrategyRegistry::with_config(head_count, config),
            tokens_processed: 0,
        }
    }

    /// Run the paged-attention forward and record access metrics for each head.
    ///
    /// `context_lens` gives the KV length per sequence; we use it as the
    /// "attention distance" proxy (full context = retrieval, short = streaming).
    #[allow(clippy::too_many_arguments)]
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
        let out = crate::paged_attention(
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

        let (num_seqs, num_heads, _head_size) = q.dims3()?;
        if num_heads != self.registry.head_count() {
            return Err(hanzo_ml::Error::Msg(format!(
                "cache strategy head_count mismatch: registry={} q={num_heads}",
                self.registry.head_count()
            )));
        }
        let cls = context_lens.to_vec1::<u32>()?;
        let window = 64u64;
        for seq in 0..num_seqs {
            let ctx_len = cls.get(seq).copied().unwrap_or(1).max(1) as u64;
            let old_weight = if ctx_len > window {
                (ctx_len - window) as f32 / ctx_len as f32
            } else {
                0.0
            };
            for head in 0..num_heads {
                self.registry.observe_access(
                    head,
                    ctx_len,
                    old_weight,
                    1.0,
                    ctx_len.min(16),
                )?;
            }
        }

        self.tokens_processed += (num_seqs * num_heads) as u64;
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

    /// Clear a user override for a head.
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

    /// Total tokens observed by the strategy tracker.
    pub fn tokens_processed(&self) -> u64 {
        self.tokens_processed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_wraps_registry_with_head_count() {
        let wrapped = PagedAttentionWithStrategy::new(4);
        assert_eq!(wrapped.head_count(), 4);
        assert_eq!(wrapped.tokens_processed(), 0);
        assert_eq!(wrapped.step(), 0);
        for i in 0..4 {
            assert_eq!(
                wrapped.strategy_for(i).unwrap().strategy,
                CacheStrategy::Adaptive
            );
        }
        let stats = wrapped.stats();
        assert_eq!(stats.total_heads, 4);
        assert_eq!(stats.adaptive_heads, 4);
        assert_eq!(stats.retrieval_heads, 0);
        assert_eq!(stats.streaming_heads, 0);
    }

    #[test]
    fn overrides_reflect_in_stats() {
        let mut wrapped = PagedAttentionWithStrategy::new(3);
        wrapped.force_strategy(0, CacheStrategy::Retrieval).unwrap();
        wrapped.force_strategy(1, CacheStrategy::Streaming).unwrap();
        let stats = wrapped.stats();
        assert_eq!(stats.retrieval_heads, 1);
        assert_eq!(stats.streaming_heads, 1);
        assert_eq!(stats.adaptive_heads, 1);
        assert_eq!(stats.total_heads, 3);
        assert_eq!(
            wrapped.unforce_strategy(0),
            Some(CacheStrategy::Retrieval)
        );
    }
}
