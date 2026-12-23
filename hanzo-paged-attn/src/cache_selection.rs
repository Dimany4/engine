// Copyright 2026 Hanzo AI, Inc.
// SPDX-License-Identifier: MIT

//! Cache selection integration for long-context paged attention.
//!
//! Connects [`hanzo_kv_fabric::cache_strategy::AdaptiveSelector`] with the paged
//! KV cache so each attention head is classified as **retrieval** (keep full KV
//! window) or **streaming** (drop/quantize old keys), following bounty #52.
//!
//! This module is the fabric-level *policy* layer: it records per-head access
//! metrics during decode/prefill and exposes the chosen strategy per head. It
//! does not move K/V tensors or build attention masks — that belongs to the
//! engine attention path once the scheduler consumes the strategy decision.

use std::sync::atomic::{AtomicU64, Ordering};

use hanzo_kv_fabric::cache_strategy::{
    AdaptiveConfig, AdaptiveSelector, CacheStrategy, CacheStrategyError,
};

/// Per-head strategy decision with access context.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HeadStrategy {
    pub head_idx: usize,
    pub strategy: CacheStrategy,
    pub confidence: f32,
}

/// Registry of per-head cache strategies backed by an online adaptive selector.
///
/// Thread-safe; all methods take `&self`.
pub struct HeadStrategyRegistry {
    selector: AdaptiveSelector,
    step: AtomicU64,
    head_count: usize,
}

impl HeadStrategyRegistry {
    /// Create a registry for `head_count` attention heads with default config.
    pub fn new(head_count: usize) -> Self {
        Self {
            selector: AdaptiveSelector::with_heads(head_count),
            step: AtomicU64::new(0),
            head_count,
        }
    }

    /// Create a registry with a custom [`AdaptiveConfig`].
    pub fn with_config(head_count: usize, config: AdaptiveConfig) -> Self {
        Self {
            selector: AdaptiveSelector::with_heads_and_config(head_count, config),
            step: AtomicU64::new(0),
            head_count,
        }
    }

    /// Record one attention access observation for `head_idx`.
    ///
    /// `attention_distance` is the token distance from query to attended key
    /// (0 = current token). `old_key_weight` is attention weight placed on keys
    /// outside the streaming window. `total_weight` is the total attention weight
    /// for this query. `distinct_keys` is the number of distinct key positions
    /// touched by this query.
    pub fn observe_access(
        &self,
        head_idx: usize,
        attention_distance: u64,
        old_key_weight: f32,
        total_weight: f32,
        distinct_keys: u64,
    ) -> Result<(), hanzo_kv_fabric::cache_strategy::CacheStrategyError> {
        let step = self.step.fetch_add(1, Ordering::Relaxed);
        let _ = step; // rotation handled inside selector.observe via rotation_steps
        self.selector.observe(
            head_idx,
            attention_distance,
            old_key_weight,
            total_weight,
            distinct_keys,
        )
    }

    /// Return the current strategy for `head_idx`.
    pub fn strategy_for(&self, head_idx: usize) -> Result<HeadStrategy, CacheStrategyError> {
        let strategy = self.selector.strategy_for(head_idx)?;
        let confidence = self
            .selector
            .classifications()
            .get(head_idx)
            .map(|c| c.confidence)
            .unwrap_or(0.0);
        Ok(HeadStrategy {
            head_idx,
            strategy,
            confidence,
        })
    }

    /// Return strategies for all heads.
    pub fn strategies(&self) -> Vec<HeadStrategy> {
        let classifications = self.selector.classifications();
        (0..self.head_count)
            .map(|i| {
                classifications.get(i).map_or(
                    HeadStrategy {
                        head_idx: i,
                        strategy: CacheStrategy::Adaptive,
                        confidence: 0.0,
                    },
                    |c| HeadStrategy {
                        head_idx: i,
                        strategy: c.strategy,
                        confidence: c.confidence,
                    },
                )
            })
            .collect()
    }

    /// Force a strategy for a head (user override). Returns the previous value.
    pub fn force_strategy(
        &self,
        head_idx: usize,
        strategy: CacheStrategy,
    ) -> Result<Option<CacheStrategy>, CacheStrategyError> {
        self.selector.force_strategy(head_idx, strategy)
    }

    /// Clear a user override for a head.
    pub fn unforce_strategy(&self, head_idx: usize) -> Option<CacheStrategy> {
        self.selector.unforce_strategy(head_idx)
    }

    /// Current step counter.
    pub fn step(&self) -> u64 {
        self.step.load(Ordering::Relaxed)
    }

    /// Number of heads registered.
    pub fn head_count(&self) -> usize {
        self.head_count
    }

    /// Scheduler-facing retention tag for one head's KV pages.
    ///
    /// Retrieval and not-yet-classified (Adaptive) heads default to full
    /// retention; only a head explicitly classified as Streaming carries the
    /// Streaming tag. The tag itself moves no tensors: a consumer that wants
    /// to reclaim old keys asks [`Self::should_drop_old_keys`].
    pub fn page_tag_for(&self, head_idx: usize) -> PageStrategyTag {
        match self.strategy_for(head_idx) {
            Ok(st) => match st.strategy {
                CacheStrategy::Retrieval => PageStrategyTag::Retrieval,
                CacheStrategy::Streaming => PageStrategyTag::Streaming,
                CacheStrategy::Adaptive => PageStrategyTag::Unclassified,
            },
            Err(_) => PageStrategyTag::Unclassified,
        }
    }

    /// Whether the scheduler may drop/aggressively quantize old KV pages for
    /// this head. Fail-safe: true only for a definitively Streaming head.
    pub fn should_drop_old_keys(&self, head_idx: usize) -> bool {
        self.page_tag_for(head_idx) == PageStrategyTag::Streaming
    }
}

impl Default for HeadStrategyRegistry {
    fn default() -> Self {
        Self::new(32) // common default for many LLMs
    }
}

/// Aggregate cache statistics for scorecard reporting (bounty #52).
#[derive(Debug, Clone, Default)]
pub struct SelectionStats {
    pub retrieval_heads: usize,
    pub streaming_heads: usize,
    pub adaptive_heads: usize,
    pub total_heads: usize,
    pub total_queries: u64,
}

impl SelectionStats {
    /// Compute stats from a registry's strategies.
    pub fn from_registry(registry: &HeadStrategyRegistry) -> Self {
        let strategies = registry.strategies();
        let mut s = Self {
            total_heads: strategies.len(),
            ..Default::default()
        };
        for st in strategies {
            match st.strategy {
                CacheStrategy::Retrieval => s.retrieval_heads += 1,
                CacheStrategy::Streaming => s.streaming_heads += 1,
                CacheStrategy::Adaptive => s.adaptive_heads += 1,
            }
        }
        s
    }
}

/// KV cache page tagging for retrieval vs streaming heads.
///
/// Used by the paged attention path to mark which pages belong to which head
/// strategy, so the scheduler can apply different retention/eviction policies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PageStrategyTag {
    /// Page belongs to a retrieval head — keep full precision, longer retention.
    Retrieval,
    /// Page belongs to a streaming head — can be aggressively quantized/evicted.
    Streaming,
    /// Page not yet classified — default to full retention.
    Unclassified,
}

impl Default for PageStrategyTag {
    fn default() -> Self {
        Self::Unclassified
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_is_adaptive() {
        let reg = HeadStrategyRegistry::new(4);
        for i in 0..4 {
            let st = reg.strategy_for(i).unwrap();
            assert_eq!(st.strategy, CacheStrategy::Adaptive);
        }
    }

    #[test]
    fn observe_and_classify_retrieval() {
        let config = hanzo_kv_fabric::cache_strategy::AdaptiveConfig {
            retrieval_threshold: 0.30,
            streaming_threshold: 0.10,
            min_queries: 1,
            rotation_steps: 1,
            ..Default::default()
        };
        let reg = HeadStrategyRegistry::with_config(2, config);
        for _ in 0..10 {
            reg.observe_access(0, 1024, 0.9, 1.0, 50).unwrap();
        }
        reg.step(); // advance to trigger rotation boundary
        let _ = reg.observe_access(0, 0, 0.0, 1.0, 1).unwrap();
        assert_eq!(reg.strategy_for(0).unwrap().strategy, CacheStrategy::Retrieval);
    }

    #[test]
    fn observe_and_classify_streaming() {
        let config = hanzo_kv_fabric::cache_strategy::AdaptiveConfig {
            retrieval_threshold: 0.30,
            streaming_threshold: 0.10,
            min_queries: 1,
            rotation_steps: 1,
            ..Default::default()
        };
        let reg = HeadStrategyRegistry::with_config(2, config);
        for _ in 0..10 {
            reg.observe_access(1, 1, 0.01, 1.0, 2).unwrap();
        }
        reg.step();
        let _ = reg.observe_access(1, 0, 0.0, 1.0, 1).unwrap();
        assert_eq!(
            reg.strategy_for(1).unwrap().strategy,
            CacheStrategy::Streaming
        );
    }

    #[test]
    fn stats_from_registry() {
        let reg = HeadStrategyRegistry::new(3);
        reg.force_strategy(0, CacheStrategy::Retrieval).unwrap();
        reg.force_strategy(1, CacheStrategy::Streaming).unwrap();
        let stats = SelectionStats::from_registry(&reg);
        assert_eq!(stats.retrieval_heads, 1);
        assert_eq!(stats.streaming_heads, 1);
        assert_eq!(stats.adaptive_heads, 1);
        assert_eq!(stats.total_heads, 3);
    }

    #[test]
    fn page_tag_defaults() {
        assert_eq!(PageStrategyTag::default(), PageStrategyTag::Unclassified);
        assert_ne!(PageStrategyTag::Retrieval, PageStrategyTag::Streaming);
    }

    #[test]
    fn scheduler_tags_only_streaming_heads_for_drop() {
        let reg = HeadStrategyRegistry::new(3);
        // Unclassified heads keep full retention (fail-safe).
        for i in 0..3 {
            assert_eq!(reg.page_tag_for(i), PageStrategyTag::Unclassified);
            assert!(!reg.should_drop_old_keys(i));
        }
        reg.force_strategy(0, CacheStrategy::Retrieval).unwrap();
        reg.force_strategy(1, CacheStrategy::Streaming).unwrap();
        assert_eq!(reg.page_tag_for(0), PageStrategyTag::Retrieval);
        assert!(!reg.should_drop_old_keys(0));
        assert_eq!(reg.page_tag_for(1), PageStrategyTag::Streaming);
        assert!(reg.should_drop_old_keys(1));
        assert_eq!(reg.page_tag_for(2), PageStrategyTag::Unclassified);
    }
}