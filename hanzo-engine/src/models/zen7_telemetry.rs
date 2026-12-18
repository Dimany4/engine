//! Process-wide runtime dispatch and decode-graph telemetry for Zen 7 optimization tracks.
//!
//! Counts host dispatches (including graph capture), not launches inside graph replay.
//! Token counts are per layer. Synchronizations count explicit device readbacks in QSA.
//! Collect in an isolated process. Concurrent callers contribute to the same totals.
//! Uses relaxed `AtomicU64` counters on hot paths (no locks, no host-device syncs) so
//! benchmarks, qualification harnesses, and unit tests can verify:
//! - Track 1: Fused CUDA GGUF MoE (`moe_gate_up_silu`, `moe_down_weighted_combine`) actually
//!   executes in full Zen 7 forward passes vs fallback paths.
//! - Track 2: QSA dense-prefix vs fused sparse prefill (CUDA/ROCm/Metal/DSL vs CPU fallback),
//!   exact sparse tokens processed, and GPU->CPU synchronization counts.
//! - Track 3: Decode graph capture/replay/eviction counts, personalized graph replays
//!   (`SwitchLinearAdapter` / `CompressedDeltaBundle` / `DeltaStack`), and eager fallback counts
//!   broken down by exact reason.

use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};

/// Exact reason a decode step fell back from CUDA/ROCm decode graph execution to eager execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DecodeGraphFallbackReason {
    DisabledOrUnsupported,
    DraftNeedsTargetHiddens,
    OffsetZero,
    BatchGtOne,
    MtpAttached,
    AdapterOrDelta,
    ContextualMemoryGate,
    ValueProjDelta,
    LsaActive,
    PrefillOrCachedTokens,
    Fp8KvWarmup,
    CaptureDenied,
    CaptureFailed,
    Other,
}

// Generate each field, load, reset and delta together so counters cannot disappear
// from one of the reporting paths when adding new backends.
macro_rules! perf_counters {
    ($($name:ident),+ $(,)?) => {
        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
        pub struct Zen7PerfSnapshot {
            $(pub $name: u64,)+
        }
        struct AtomicZen7PerfCounters {
            $($name: AtomicU64,)+
        }
        static COUNTERS: AtomicZen7PerfCounters = AtomicZen7PerfCounters {
            $($name: AtomicU64::new(0),)+
        };

        impl Zen7PerfSnapshot {
            pub fn delta_since(&self, earlier: &Self) -> Self {
                Self { $($name: self.$name.saturating_sub(earlier.$name),)+ }
            }
        }
        pub fn snapshot() -> Zen7PerfSnapshot {
            Zen7PerfSnapshot { $($name: COUNTERS.$name.load(Ordering::Relaxed),)+ }
        }
        /// Reset only when all measured inference is quiescent.
        pub fn reset() {
            $(COUNTERS.$name.store(0, Ordering::Relaxed);)+
        }
    };
}

perf_counters! {
    moe_gguf_gate_up_silu_fused,
    moe_gguf_gate_up_fallback,
    moe_gguf_down_weighted_combine_fused,
    moe_gguf_down_fallback,
    moe_nvfp4_fused,
    moe_quant_metal_afq_fused,
    moe_quant_fallback,
    qsa_dense_prefix_gpu_calls,
    qsa_dense_prefix_tokens,
    qsa_sparse_prefill_cuda_calls,
    qsa_sparse_prefill_rocm_calls,
    qsa_sparse_prefill_metal_calls,
    qsa_sparse_prefill_dsl_calls,
    qsa_sparse_prefill_cpu_fallback_calls,
    qsa_sparse_prefill_tokens,
    qsa_gpu_to_cpu_syncs,
    qsa_decode_graph_steps,
    qsa_decode_eager_steps,
    decode_graph_captures,
    decode_graph_replays,
    decode_graph_evictions,
    decode_graph_personalized_replays,
    decode_fallback_disabled_or_unsupported,
    decode_fallback_draft_hiddens,
    decode_fallback_offset_zero,
    decode_fallback_batch_gt_1,
    decode_fallback_mtp,
    decode_fallback_adapter_or_delta,
    decode_fallback_contextual_memory_gate,
    decode_fallback_value_proj_delta,
    decode_fallback_lsa_active,
    decode_fallback_prefill_or_cached,
    decode_fallback_fp8_kv_warmup,
    decode_fallback_capture_denied,
    decode_fallback_capture_failed,
    decode_fallback_other,
}

impl Zen7PerfSnapshot {
    /// Total decode steps that fell back to eager execution (excluding prefill chunks).
    pub fn total_decode_fallbacks(&self) -> u64 {
        self.decode_fallback_disabled_or_unsupported
            + self.decode_fallback_draft_hiddens
            + self.decode_fallback_offset_zero
            + self.decode_fallback_batch_gt_1
            + self.decode_fallback_mtp
            + self.decode_fallback_adapter_or_delta
            + self.decode_fallback_contextual_memory_gate
            + self.decode_fallback_value_proj_delta
            + self.decode_fallback_lsa_active
            + self.decode_fallback_fp8_kv_warmup
            + self.decode_fallback_capture_denied
            + self.decode_fallback_capture_failed
            + self.decode_fallback_other
    }

    /// Steady-state eligible single-token decode fallbacks (excludes offset==0 and FP8 KV warmup).
    pub fn steady_state_decode_fallbacks(&self) -> u64 {
        self.decode_fallback_disabled_or_unsupported
            + self.decode_fallback_draft_hiddens
            + self.decode_fallback_batch_gt_1
            + self.decode_fallback_mtp
            + self.decode_fallback_adapter_or_delta
            + self.decode_fallback_contextual_memory_gate
            + self.decode_fallback_value_proj_delta
            + self.decode_fallback_lsa_active
            + self.decode_fallback_capture_denied
            + self.decode_fallback_capture_failed
            + self.decode_fallback_other
    }

    /// Percentage of all single-token decode steps (replays + captures + decode fallbacks)
    /// satisfied via CUDA/ROCm decode graph replay.
    pub fn decode_graph_replay_pct(&self) -> f64 {
        let denom =
            self.decode_graph_replays + self.decode_graph_captures + self.total_decode_fallbacks();
        if denom == 0 {
            0.0
        } else {
            100.0 * (self.decode_graph_replays as f64) / (denom as f64)
        }
    }

    /// Percentage of eligible steady-state single-token decode steps (post-capture, excluding
    /// offset==0 and FP8 KV calibration warmup) satisfied via graph replay.
    pub fn steady_state_graph_replay_pct(&self) -> f64 {
        let denom = self.decode_graph_replays + self.steady_state_decode_fallbacks();
        if denom == 0 {
            0.0
        } else {
            100.0 * (self.decode_graph_replays as f64) / (denom as f64)
        }
    }

    /// Total fused GPU QSA sparse prefill calls across CUDA/ROCm/Metal/DSL.
    pub fn total_qsa_sparse_prefill_gpu_calls(&self) -> u64 {
        self.qsa_sparse_prefill_cuda_calls
            + self.qsa_sparse_prefill_rocm_calls
            + self.qsa_sparse_prefill_metal_calls
            + self.qsa_sparse_prefill_dsl_calls
    }
}

#[allow(dead_code)]
#[inline]
pub(crate) fn record_moe_gguf_gate_up_silu_fused() {
    COUNTERS
        .moe_gguf_gate_up_silu_fused
        .fetch_add(1, Ordering::Relaxed);
}
#[allow(dead_code)]
#[inline]
pub(crate) fn record_moe_gguf_gate_up_fallback() {
    COUNTERS
        .moe_gguf_gate_up_fallback
        .fetch_add(1, Ordering::Relaxed);
}
#[allow(dead_code)]
#[inline]
pub(crate) fn record_moe_gguf_down_weighted_combine_fused() {
    COUNTERS
        .moe_gguf_down_weighted_combine_fused
        .fetch_add(1, Ordering::Relaxed);
}
#[allow(dead_code)]
#[inline]
pub(crate) fn record_moe_gguf_down_fallback() {
    COUNTERS
        .moe_gguf_down_fallback
        .fetch_add(1, Ordering::Relaxed);
}
#[allow(dead_code)]
#[inline]
pub(crate) fn record_moe_nvfp4_fused() {
    COUNTERS.moe_nvfp4_fused.fetch_add(1, Ordering::Relaxed);
}
#[allow(dead_code)]
#[inline]
pub(crate) fn record_moe_quant_metal_afq_fused() {
    COUNTERS
        .moe_quant_metal_afq_fused
        .fetch_add(1, Ordering::Relaxed);
}
#[allow(dead_code)]
#[inline]
pub(crate) fn record_moe_quant_fallback() {
    COUNTERS.moe_quant_fallback.fetch_add(1, Ordering::Relaxed);
}

#[allow(dead_code)]
#[inline]
pub(crate) fn record_qsa_dense_prefix_gpu(tokens: usize) {
    COUNTERS
        .qsa_dense_prefix_gpu_calls
        .fetch_add(1, Ordering::Relaxed);
    COUNTERS
        .qsa_dense_prefix_tokens
        .fetch_add(tokens as u64, Ordering::Relaxed);
}
#[allow(dead_code)]
#[inline]
pub(crate) fn record_qsa_sparse_prefill_cuda(tokens: usize) {
    COUNTERS
        .qsa_sparse_prefill_cuda_calls
        .fetch_add(1, Ordering::Relaxed);
    COUNTERS
        .qsa_sparse_prefill_tokens
        .fetch_add(tokens as u64, Ordering::Relaxed);
}
#[allow(dead_code)]
#[inline]
pub(crate) fn record_qsa_sparse_prefill_rocm(tokens: usize) {
    COUNTERS
        .qsa_sparse_prefill_rocm_calls
        .fetch_add(1, Ordering::Relaxed);
    COUNTERS
        .qsa_sparse_prefill_tokens
        .fetch_add(tokens as u64, Ordering::Relaxed);
}
#[allow(dead_code)]
#[inline]
pub(crate) fn record_qsa_sparse_prefill_metal(tokens: usize) {
    COUNTERS
        .qsa_sparse_prefill_metal_calls
        .fetch_add(1, Ordering::Relaxed);
    COUNTERS
        .qsa_sparse_prefill_tokens
        .fetch_add(tokens as u64, Ordering::Relaxed);
}
#[allow(dead_code)]
#[inline]
pub(crate) fn record_qsa_sparse_prefill_dsl(tokens: usize) {
    COUNTERS
        .qsa_sparse_prefill_dsl_calls
        .fetch_add(1, Ordering::Relaxed);
    COUNTERS
        .qsa_sparse_prefill_tokens
        .fetch_add(tokens as u64, Ordering::Relaxed);
}
#[allow(dead_code)]
#[inline]
pub(crate) fn record_qsa_sparse_prefill_cpu_fallback(tokens: usize) {
    COUNTERS
        .qsa_sparse_prefill_cpu_fallback_calls
        .fetch_add(1, Ordering::Relaxed);
    COUNTERS
        .qsa_sparse_prefill_tokens
        .fetch_add(tokens as u64, Ordering::Relaxed);
}
#[allow(dead_code)]
#[inline]
pub(crate) fn record_qsa_gpu_to_cpu_sync() {
    COUNTERS
        .qsa_gpu_to_cpu_syncs
        .fetch_add(1, Ordering::Relaxed);
}
#[allow(dead_code)]
#[inline]
pub(crate) fn record_qsa_decode_graph_step() {
    COUNTERS
        .qsa_decode_graph_steps
        .fetch_add(1, Ordering::Relaxed);
}
#[allow(dead_code)]
#[inline]
pub(crate) fn record_qsa_decode_eager_step() {
    COUNTERS
        .qsa_decode_eager_steps
        .fetch_add(1, Ordering::Relaxed);
}

#[allow(dead_code)]
#[inline]
pub(crate) fn record_decode_graph_capture() {
    COUNTERS
        .decode_graph_captures
        .fetch_add(1, Ordering::Relaxed);
}
#[allow(dead_code)]
#[inline]
pub(crate) fn record_decode_graph_replay(personalized: bool) {
    COUNTERS
        .decode_graph_replays
        .fetch_add(1, Ordering::Relaxed);
    if personalized {
        COUNTERS
            .decode_graph_personalized_replays
            .fetch_add(1, Ordering::Relaxed);
    }
}
#[allow(dead_code)]
#[inline]
pub(crate) fn record_decode_graph_eviction() {
    COUNTERS
        .decode_graph_evictions
        .fetch_add(1, Ordering::Relaxed);
}
#[allow(dead_code)]
#[inline]
pub(crate) fn record_decode_graph_fallback(reason: DecodeGraphFallbackReason) {
    let slot = match reason {
        DecodeGraphFallbackReason::DisabledOrUnsupported => {
            &COUNTERS.decode_fallback_disabled_or_unsupported
        }
        DecodeGraphFallbackReason::DraftNeedsTargetHiddens => {
            &COUNTERS.decode_fallback_draft_hiddens
        }
        DecodeGraphFallbackReason::OffsetZero => &COUNTERS.decode_fallback_offset_zero,
        DecodeGraphFallbackReason::BatchGtOne => &COUNTERS.decode_fallback_batch_gt_1,
        DecodeGraphFallbackReason::MtpAttached => &COUNTERS.decode_fallback_mtp,
        DecodeGraphFallbackReason::AdapterOrDelta => &COUNTERS.decode_fallback_adapter_or_delta,
        DecodeGraphFallbackReason::ContextualMemoryGate => {
            &COUNTERS.decode_fallback_contextual_memory_gate
        }
        DecodeGraphFallbackReason::ValueProjDelta => &COUNTERS.decode_fallback_value_proj_delta,
        DecodeGraphFallbackReason::LsaActive => &COUNTERS.decode_fallback_lsa_active,
        DecodeGraphFallbackReason::PrefillOrCachedTokens => {
            &COUNTERS.decode_fallback_prefill_or_cached
        }
        DecodeGraphFallbackReason::Fp8KvWarmup => &COUNTERS.decode_fallback_fp8_kv_warmup,
        DecodeGraphFallbackReason::CaptureDenied => &COUNTERS.decode_fallback_capture_denied,
        DecodeGraphFallbackReason::CaptureFailed => &COUNTERS.decode_fallback_capture_failed,
        DecodeGraphFallbackReason::Other => &COUNTERS.decode_fallback_other,
    };
    slot.fetch_add(1, Ordering::Relaxed);
}

pub mod sampled_tokens;

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn replay_denominators_exclude_prefill_and_account_for_warmup() {
        let earlier = Zen7PerfSnapshot {
            decode_graph_replays: 11,
            ..Default::default()
        };
        let later = Zen7PerfSnapshot {
            decode_graph_replays: 110,
            decode_graph_captures: 1,
            decode_fallback_fp8_kv_warmup: 4,
            decode_fallback_offset_zero: 2,
            decode_fallback_prefill_or_cached: 123,
            decode_fallback_adapter_or_delta: 1,
            ..Default::default()
        };
        let window = later.delta_since(&earlier);
        assert_eq!(window.steady_state_graph_replay_pct(), 99.);
        assert_eq!(window.total_decode_fallbacks(), 7);
        assert_eq!(window.decode_graph_replay_pct(), 9900. / 107.);
        assert_eq!(earlier.delta_since(&later), Zen7PerfSnapshot::default());
        assert_eq!(
            earlier.delta_since(&later).steady_state_graph_replay_pct(),
            0.
        );
    }
}
