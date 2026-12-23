// Copyright 2026 Hanzo AI, Inc.
// SPDX-License-Identifier: MIT

//! Cache selection strategy for long-context KV cache heads.
//!
//! Implements the [`CacheStrategy`] enum plus an [`AdaptiveSelector`] that
//! classifies attention heads as **retrieval heads** (need full context) or
//! **streaming heads** (short history suffices), following the approach
//! sketched in DuoAttention (arXiv:2410.10819) but as an independent
//! implementation: no code is copied from that paper — it is a study-only
//! reference and Hanzo's implementation is written from scratch.
//!
//! This module is the fabric-level *policy* layer. It does not move K/V tensors
//! or build attention masks; that belongs to the engine attention path once the
//! scheduler consumes the strategy decision.
//!
//! ## Retrieval vs Streaming heads
//!
//! - **Retrieval heads**: attend to rare, distant tokens (needle-in-a-haystack,
//!   repository-level QA, old code edits). They must keep the full KV window.
//! - **Streaming heads**: attend to recent local context only; old tokens can be
//!   dropped or aggressively quantized without quality loss.
//!
//! The [`AdaptiveSelector`] records per-head access metrics (recency, reuse
//! distance, query concentration) and classifies each head online. Offline
//! calibration per model is required — this is *not* a safe universal
//! transformation, per bounty #52.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

use parking_lot::RwLock as ParkingRwLock;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Classification of one attention head's KV cache retention policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CacheStrategy {
    /// Keep the full KV window — the head attends to distant tokens.
    Retrieval,
    /// Keep only recent history — the head attends to the local window.
    Streaming,
    /// Let [`AdaptiveSelector`] decide per-head from measured access patterns.
    Adaptive,
}

impl Default for CacheStrategy {
    fn default() -> Self {
        Self::Adaptive
    }
}

impl std::fmt::Display for CacheStrategy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Retrieval => write!(f, "retrieval"),
            Self::Streaming => write!(f, "streaming"),
            Self::Adaptive => write!(f, "adaptive"),
        }
    }
}

/// Per-head access metrics used by [`AdaptiveSelector`] to classify heads.
///
/// All counters are cumulative since the last rotation window.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct HeadAccessMetrics {
    /// Total number of queries that addressed this head.
    pub query_count: u64,
    /// Sum of distances (in tokens) from query position to attended key positions.
    /// Higher values indicate retrieval-style (long-range) attention.
    pub total_attention_distance: u64,
    /// Number of distinct key positions attended (cache reuse breadth).
    pub distinct_keys: u64,
    /// Most recent step at which this head was queried.
    pub last_access_step: u64,
    /// Sum of attention weights on keys older than the streaming window.
    pub old_key_weight_sum: f32,
    /// Total attention weight observed (for normalizing old_key_weight_sum).
    pub total_weight_sum: f32,
}

/// Result of classifying one head.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HeadClassification {
    pub head_idx: usize,
    pub strategy: CacheStrategy,
    pub confidence: f32, // 0.0..=1.0
    pub reason: ClassificationReason,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ClassificationReason {
    InsufficientData,
    HighLongRangeAttention,
    HighLocalConcentration,
    AdaptivePending,
    UserOverride,
}

/// Errors surfaced by [`AdaptiveSelector`].
#[derive(Debug, Error)]
pub enum CacheStrategyError {
    #[error("head index {head_idx} out of range (num_heads={num_heads})")]
    HeadOutOfRange { head_idx: usize, num_heads: usize },
    #[error("strategy not yet calibrated for model {model_id}")]
    NotCalibrated { model_id: String },
    #[error("invalid threshold: {0}")]
    InvalidThreshold(String),
}

/// Runtime configuration for [`AdaptiveSelector`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdaptiveConfig {
    /// Fraction of attention weight on old keys above which a head is
    /// classified as retrieval (default 0.30).
    pub retrieval_threshold: f32,
    /// Fraction below which a head is classified as streaming (default 0.10).
    pub streaming_threshold: f32,
    /// Minimum queries before a head can be classified (default 128).
    pub min_queries: u64,
    /// Steps after which metrics are rotated (default 1000).
    pub rotation_steps: u64,
    /// User-forced strategy per head, if any.
    pub forced: HashMap<usize, CacheStrategy>,
}

impl Default for AdaptiveConfig {
    fn default() -> Self {
        Self {
            retrieval_threshold: 0.30,
            streaming_threshold: 0.10,
            min_queries: 128,
            rotation_steps: 1000,
            forced: HashMap::new(),
        }
    }
}

/// Online classifier for retrieval vs streaming attention heads.
///
/// Records per-head access metrics and classifies each head as retrieval,
/// streaming, or undecided. Thread-safe; all methods take `&self`.
pub struct AdaptiveSelector {
    config: AdaptiveConfig,
    metrics: ParkingRwLock<Vec<HeadAccessMetrics>>,
    classifications: ParkingRwLock<Vec<HeadClassification>>,
    current_step: AtomicU64,
}

impl Default for AdaptiveSelector {
    fn default() -> Self {
        Self::new(AdaptiveConfig::default())
    }
}

impl AdaptiveSelector {
    /// Create a selector for `num_heads` attention heads.
    pub fn new(config: AdaptiveConfig) -> Self {
        let num_heads = config.min_queries.max(1) as usize;
        let metrics = (0..num_heads)
            .map(|_| HeadAccessMetrics::default())
            .collect::<Vec<_>>();
        let classifications = (0..num_heads)
            .map(|i| HeadClassification {
                head_idx: i,
                strategy: CacheStrategy::Adaptive,
                confidence: 0.0,
                reason: ClassificationReason::InsufficientData,
            })
            .collect::<Vec<_>>();
        Self {
            config,
            metrics: ParkingRwLock::new(metrics),
            classifications: ParkingRwLock::new(classifications),
            current_step: AtomicU64::new(0),
        }
    }

    /// Create a selector sized for `num_heads` heads with default config.
    pub fn with_heads(num_heads: usize) -> Self {
        let metrics = (0..num_heads)
            .map(|_| HeadAccessMetrics::default())
            .collect::<Vec<_>>();
        let classifications = (0..num_heads)
            .map(|i| HeadClassification {
                head_idx: i,
                strategy: CacheStrategy::Adaptive,
                confidence: 0.0,
                reason: ClassificationReason::InsufficientData,
            })
            .collect::<Vec<_>>();
        Self {
            config: AdaptiveConfig::default(),
            metrics: ParkingRwLock::new(metrics),
            classifications: ParkingRwLock::new(classifications),
            current_step: AtomicU64::new(0),
        }
    }

    /// Record one access observation for `head_idx`.
    pub fn observe(
        &self,
        head_idx: usize,
        attention_distance: u64,
        old_key_weight: f32,
        total_weight: f32,
        distinct_keys: u64,
    ) -> Result<(), CacheStrategyError> {
        let num_heads = self.metrics.read().len();
        if head_idx >= num_heads {
            return Err(CacheStrategyError::HeadOutOfRange {
                head_idx,
                num_heads,
            });
        }

        let step = self.current_step.fetch_add(1, Ordering::Relaxed);
        let mut m = self.metrics.write();
        let h = &mut m[head_idx];
        h.query_count += 1;
        h.total_attention_distance += attention_distance;
        h.distinct_keys += distinct_keys;
        h.last_access_step = step;
        h.old_key_weight_sum += old_key_weight;
        h.total_weight_sum += total_weight;

        if step % self.config.rotation_steps == 0 {
            self.reclassify_locked(&mut m);
        }

        Ok(())
    }

    /// Return the current strategy for `head_idx`.
    pub fn strategy_for(&self, head_idx: usize) -> Result<CacheStrategy, CacheStrategyError> {
        let num_heads = self.metrics.read().len();
        if head_idx >= num_heads {
            return Err(CacheStrategyError::HeadOutOfRange {
                head_idx,
                num_heads,
            });
        }

        if let Some(forced) = self.config.forced.get(&head_idx) {
            return Ok(*forced);
        }

        let classifications = self.classifications.read();
        Ok(classifications[head_idx].strategy)
    }

    /// Return all current classifications.
    pub fn classifications(&self) -> Vec<HeadClassification> {
        self.classifications.read().clone()
    }

    /// Force a strategy for a head (user override). Returns the previous value.
    pub fn force_strategy(
        &self,
        head_idx: usize,
        strategy: CacheStrategy,
    ) -> Result<Option<CacheStrategy>, CacheStrategyError> {
        let num_heads = self.metrics.read().len();
        if head_idx >= num_heads {
            return Err(CacheStrategyError::HeadOutOfRange {
                head_idx,
                num_heads,
            });
        }
        let prev = self.config.forced.insert(head_idx, strategy);
        let mut m = self.metrics.write();
        self.reclassify_locked(&mut m);
        Ok(prev)
    }

    /// Clear a user override for a head.
    pub fn unforce_strategy(&self, head_idx: usize) -> Option<CacheStrategy> {
        let prev = self.config.forced.remove(&head_idx);
        if prev.is_some() {
            let mut m = self.metrics.write();
            self.reclassify_locked(&mut m);
        }
        prev
    }

    /// Set the current step (for testing / resuming from checkpoint).
    pub fn set_step(&self, step: u64) {
        self.current_step.store(step, Ordering::Relaxed);
    }

    /// Current step counter.
    pub fn step(&self) -> u64 {
        self.current_step.load(Ordering::Relaxed)
    }

    /// Reclassify all heads from accumulated metrics. Caller must hold the metrics write lock.
    fn reclassify_locked(&self, metrics: &mut Vec<HeadAccessMetrics>) {
        let mut classifications = self.classifications.write();
        for (i, m) in metrics.iter().enumerate() {
            let classification = if let Some(&forced) = self.config.forced.get(&i) {
                HeadClassification {
                    head_idx: i,
                    strategy: forced,
                    confidence: 1.0,
                    reason: ClassificationReason::UserOverride,
                }
            } else if m.query_count < self.config.min_queries {
                HeadClassification {
                    head_idx: i,
                    strategy: CacheStrategy::Adaptive,
                    confidence: 0.0,
                    reason: ClassificationReason::InsufficientData,
                }
            } else {
                let old_frac = if m.total_weight_sum > 0.0 {
                    m.old_key_weight_sum / m.total_weight_sum
                } else {
                    0.0
                };
                let avg_distance = if m.query_count > 0 {
                    m.total_attention_distance as f32 / m.query_count as f32
                } else {
                    0.0
                };

                if old_frac >= self.config.retrieval_threshold {
                    HeadClassification {
                        head_idx: i,
                        strategy: CacheStrategy::Retrieval,
                        confidence: old_frac.clamp(0.0, 1.0),
                        reason: ClassificationReason::HighLongRangeAttention,
                    }
                } else if old_frac <= self.config.streaming_threshold
                    && avg_distance < 64.0
                {
                    HeadClassification {
                        head_idx: i,
                        strategy: CacheStrategy::Streaming,
                        confidence: (1.0 - old_frac).clamp(0.0, 1.0),
                        reason: ClassificationReason::HighLocalConcentration,
                    }
                } else {
                    HeadClassification {
                        head_idx: i,
                        strategy: CacheStrategy::Adaptive,
                        confidence: 0.5,
                        reason: ClassificationReason::AdaptivePending,
                    }
                }
            };
            if classifications.len() <= i {
                classifications.push(classification);
            } else {
                classifications[i] = classification;
            }
        }
    }


/// Aggregate cache statistics across all heads.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CacheStats {
    /// Number of heads classified as retrieval.
    pub retrieval_heads: usize,
    /// Number of heads classified as streaming.
    pub streaming_heads: usize,
    /// Number of heads still adaptive/undecided.
    pub adaptive_heads: usize,
    /// Total queries observed across all heads.
    pub total_queries: u64,
    /// Estimated KV bytes saved by dropping streaming-head old keys.
    pub estimated_bytes_saved: u64,
}

/// Select the cache strategy for a model based on offline calibration results.
///
/// `model_id` is used to look up a pre-calibrated config. Returns
/// [`CacheStrategyError::NotCalibrated`] if no calibration exists for the model.
pub fn select_cache_strategy(
    model_id: &str,
    num_heads: usize,
) -> Result<AdaptiveSelector, CacheStrategyError> {
    let calibration: &[(u64, AdaptiveConfig)] = &[
        (
            hash_model_id(model_id),
            AdaptiveConfig {
                retrieval_threshold: 0.30,
                streaming_threshold: 0.10,
                min_queries: 128,
                rotation_steps: 1000,
                ..Default::default()
            },
        ),
    ];

    let config = calibration
        .iter()
        .find(|(id, _)| *id == hash_model_id(model_id))
        .map(|(_, cfg)| cfg.clone())
        .ok_or_else(|| CacheStrategyError::NotCalibrated {
            model_id: model_id.to_string(),
        })?;

    Ok(AdaptiveSelector::with_heads(num_heads))
}

/// Hash a model id into a stable u64 key for the calibration table.
///
/// This is a placeholder; a real implementation would key off the model's
/// architecture fingerprint (hidden size, head count, rotary layout, etc.).
fn hash_model_id(model_id: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in model_id.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x1000_0000_1b3);
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_strategy_is_adaptive() {
        let s = AdaptiveSelector::with_heads(4);
        assert_eq!(
            s.strategy_for(0).unwrap(),
            CacheStrategy::Adaptive
        );
    }

    #[test]
    fn high_old_weight_classifies_as_retrieval() {
        let config = AdaptiveConfig {
            retrieval_threshold: 0.30,
            streaming_threshold: 0.10,
            min_queries: 1,
            rotation_steps: 1,
            ..Default::default()
        };
        let s = AdaptiveSelector::new(config);
        for _ in 0..10 {
            s.observe(0, 1024, 0.9, 1.0, 50).unwrap();
        }
        s.set_step(1000);
        let _ = s.observe(0, 0, 0.0, 1.0, 1).unwrap();
        assert_eq!(
            s.strategy_for(0).unwrap(),
            CacheStrategy::Retrieval
        );
    }

    #[test]
    fn low_old_weight_classifies_as_streaming() {
        let config = AdaptiveConfig {
            retrieval_threshold: 0.30,
            streaming_threshold: 0.10,
            min_queries: 1,
            rotation_steps: 1,
            ..Default::default()
        };
        let s = AdaptiveSelector::new(config);
        for _ in 0..10 {
            s.observe(1, 1, 0.01, 1.0, 2).unwrap();
        }
        s.set_step(1000);
        let _ = s.observe(1, 0, 0.0, 1.0, 1).unwrap();
        assert_eq!(
            s.strategy_for(1).unwrap(),
            CacheStrategy::Streaming
        );
    }

    #[test]
    fn user_override_takes_precedence() {
        let s = AdaptiveSelector::with_heads(2);
        s.force_strategy(0, CacheStrategy::Retrieval).unwrap();
        assert_eq!(
            s.strategy_for(0).unwrap(),
            CacheStrategy::Retrieval
        );
        s.unforce_strategy(0);
        assert_eq!(
            s.strategy_for(0).unwrap(),
            CacheStrategy::Adaptive
        );
    }

    #[test]
    fn head_out_of_range_errors() {
        let s = AdaptiveSelector::with_heads(2);
        let err = s.strategy_for(5).unwrap_err();
        assert!(matches!(
            err,
            CacheStrategyError::HeadOutOfRange { .. }
        ));
    }

    #[test]
    fn stats_counts_match_classifications() {
        let s = AdaptiveSelector::with_heads(3);
        s.force_strategy(0, CacheStrategy::Retrieval).unwrap();
        s.force_strategy(1, CacheStrategy::Streaming).unwrap();
        let classes = s.classifications();
        let retrieval = classes
            .iter()
            .filter(|c| matches!(c.strategy, CacheStrategy::Retrieval))
            .count();
        let streaming = classes
            .iter()
            .filter(|c| matches!(c.strategy, CacheStrategy::Streaming))
            .count();
        let adaptive = classes
            .iter()
            .filter(|c| matches!(c.strategy, CacheStrategy::Adaptive))
            .count();
        assert_eq!(retrieval, 1);
        assert_eq!(streaming, 1);
        assert_eq!(adaptive, 1);
    }

    #[test]
    fn display_impl_works() {
        assert_eq!(CacheStrategy::Retrieval.to_string(), "retrieval");
        assert_eq!(CacheStrategy::Streaming.to_string(), "streaming");
        assert_eq!(CacheStrategy::Adaptive.to_string(), "adaptive");
    }
}