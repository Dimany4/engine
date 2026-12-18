//! Zero-overhead runtime dispatch and decode-graph telemetry for Zen 7 optimization tracks.
//!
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

/// Snapshot of Zen 7 runtime dispatch, QSA, and decode-graph counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Zen7PerfSnapshot {
    // Track 1: MoE dispatch counters
    pub moe_gguf_gate_up_silu_fused: u64,
    pub moe_gguf_gate_up_fallback: u64,
    pub moe_gguf_down_weighted_combine_fused: u64,
    pub moe_gguf_down_fallback: u64,
    pub moe_nvfp4_fused: u64,
    pub moe_quant_metal_afq_fused: u64,
    pub moe_quant_fallback: u64,

    // Track 2: QSA prefill & decode counters
    pub qsa_dense_prefix_gpu_calls: u64,
    pub qsa_dense_prefix_tokens: u64,
    pub qsa_sparse_prefill_cuda_calls: u64,
    pub qsa_sparse_prefill_rocm_calls: u64,
    pub qsa_sparse_prefill_metal_calls: u64,
    pub qsa_sparse_prefill_dsl_calls: u64,
    pub qsa_sparse_prefill_cpu_fallback_calls: u64,
    pub qsa_sparse_prefill_tokens: u64,
    pub qsa_gpu_to_cpu_syncs: u64,
    pub qsa_decode_graph_steps: u64,
    pub qsa_decode_eager_steps: u64,

    // Track 3: Decode graph & fallback-by-reason counters
    pub decode_graph_captures: u64,
    pub decode_graph_replays: u64,
    pub decode_graph_evictions: u64,
    pub decode_graph_personalized_replays: u64,
    pub decode_fallback_disabled_or_unsupported: u64,
    pub decode_fallback_draft_hiddens: u64,
    pub decode_fallback_offset_zero: u64,
    pub decode_fallback_batch_gt_1: u64,
    pub decode_fallback_mtp: u64,
    pub decode_fallback_adapter_or_delta: u64,
    pub decode_fallback_contextual_memory_gate: u64,
    pub decode_fallback_value_proj_delta: u64,
    pub decode_fallback_lsa_active: u64,
    pub decode_fallback_prefill_or_cached: u64,
    pub decode_fallback_fp8_kv_warmup: u64,
    pub decode_fallback_capture_denied: u64,
    pub decode_fallback_capture_failed: u64,
    pub decode_fallback_other: u64,
}

impl Zen7PerfSnapshot {
    /// Returns the elementwise saturating delta `self - earlier`.
    pub fn delta_since(&self, earlier: &Self) -> Self {
        Self {
            moe_gguf_gate_up_silu_fused: self
                .moe_gguf_gate_up_silu_fused
                .saturating_sub(earlier.moe_gguf_gate_up_silu_fused),
            moe_gguf_gate_up_fallback: self
                .moe_gguf_gate_up_fallback
                .saturating_sub(earlier.moe_gguf_gate_up_fallback),
            moe_gguf_down_weighted_combine_fused: self
                .moe_gguf_down_weighted_combine_fused
                .saturating_sub(earlier.moe_gguf_down_weighted_combine_fused),
            moe_gguf_down_fallback: self
                .moe_gguf_down_fallback
                .saturating_sub(earlier.moe_gguf_down_fallback),
            moe_nvfp4_fused: self.moe_nvfp4_fused.saturating_sub(earlier.moe_nvfp4_fused),
            moe_quant_metal_afq_fused: self
                .moe_quant_metal_afq_fused
                .saturating_sub(earlier.moe_quant_metal_afq_fused),
            moe_quant_fallback: self
                .moe_quant_fallback
                .saturating_sub(earlier.moe_quant_fallback),

            qsa_dense_prefix_gpu_calls: self
                .qsa_dense_prefix_gpu_calls
                .saturating_sub(earlier.qsa_dense_prefix_gpu_calls),
            qsa_dense_prefix_tokens: self
                .qsa_dense_prefix_tokens
                .saturating_sub(earlier.qsa_dense_prefix_tokens),
            qsa_sparse_prefill_cuda_calls: self
                .qsa_sparse_prefill_cuda_calls
                .saturating_sub(earlier.qsa_sparse_prefill_cuda_calls),
            qsa_sparse_prefill_rocm_calls: self
                .qsa_sparse_prefill_rocm_calls
                .saturating_sub(earlier.qsa_sparse_prefill_rocm_calls),
            qsa_sparse_prefill_metal_calls: self
                .qsa_sparse_prefill_metal_calls
                .saturating_sub(earlier.qsa_sparse_prefill_metal_calls),
            qsa_sparse_prefill_dsl_calls: self
                .qsa_sparse_prefill_dsl_calls
                .saturating_sub(earlier.qsa_sparse_prefill_dsl_calls),
            qsa_sparse_prefill_cpu_fallback_calls: self
                .qsa_sparse_prefill_cpu_fallback_calls
                .saturating_sub(earlier.qsa_sparse_prefill_cpu_fallback_calls),
            qsa_sparse_prefill_tokens: self
                .qsa_sparse_prefill_tokens
                .saturating_sub(earlier.qsa_sparse_prefill_tokens),
            qsa_gpu_to_cpu_syncs: self
                .qsa_gpu_to_cpu_syncs
                .saturating_sub(earlier.qsa_gpu_to_cpu_syncs),
            qsa_decode_graph_steps: self
                .qsa_decode_graph_steps
                .saturating_sub(earlier.qsa_decode_graph_steps),
            qsa_decode_eager_steps: self
                .qsa_decode_eager_steps
                .saturating_sub(earlier.qsa_decode_eager_steps),

            decode_graph_captures: self
                .decode_graph_captures
                .saturating_sub(earlier.decode_graph_captures),
            decode_graph_replays: self
                .decode_graph_replays
                .saturating_sub(earlier.decode_graph_replays),
            decode_graph_evictions: self
                .decode_graph_evictions
                .saturating_sub(earlier.decode_graph_evictions),
            decode_graph_personalized_replays: self
                .decode_graph_personalized_replays
                .saturating_sub(earlier.decode_graph_personalized_replays),
            decode_fallback_disabled_or_unsupported: self
                .decode_fallback_disabled_or_unsupported
                .saturating_sub(earlier.decode_fallback_disabled_or_unsupported),
            decode_fallback_draft_hiddens: self
                .decode_fallback_draft_hiddens
                .saturating_sub(earlier.decode_fallback_draft_hiddens),
            decode_fallback_offset_zero: self
                .decode_fallback_offset_zero
                .saturating_sub(earlier.decode_fallback_offset_zero),
            decode_fallback_batch_gt_1: self
                .decode_fallback_batch_gt_1
                .saturating_sub(earlier.decode_fallback_batch_gt_1),
            decode_fallback_mtp: self
                .decode_fallback_mtp
                .saturating_sub(earlier.decode_fallback_mtp),
            decode_fallback_adapter_or_delta: self
                .decode_fallback_adapter_or_delta
                .saturating_sub(earlier.decode_fallback_adapter_or_delta),
            decode_fallback_contextual_memory_gate: self
                .decode_fallback_contextual_memory_gate
                .saturating_sub(earlier.decode_fallback_contextual_memory_gate),
            decode_fallback_value_proj_delta: self
                .decode_fallback_value_proj_delta
                .saturating_sub(earlier.decode_fallback_value_proj_delta),
            decode_fallback_lsa_active: self
                .decode_fallback_lsa_active
                .saturating_sub(earlier.decode_fallback_lsa_active),
            decode_fallback_prefill_or_cached: self
                .decode_fallback_prefill_or_cached
                .saturating_sub(earlier.decode_fallback_prefill_or_cached),
            decode_fallback_fp8_kv_warmup: self
                .decode_fallback_fp8_kv_warmup
                .saturating_sub(earlier.decode_fallback_fp8_kv_warmup),
            decode_fallback_capture_denied: self
                .decode_fallback_capture_denied
                .saturating_sub(earlier.decode_fallback_capture_denied),
            decode_fallback_capture_failed: self
                .decode_fallback_capture_failed
                .saturating_sub(earlier.decode_fallback_capture_failed),
            decode_fallback_other: self
                .decode_fallback_other
                .saturating_sub(earlier.decode_fallback_other),
        }
    }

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

struct AtomicZen7PerfCounters {
    moe_gguf_gate_up_silu_fused: AtomicU64,
    moe_gguf_gate_up_fallback: AtomicU64,
    moe_gguf_down_weighted_combine_fused: AtomicU64,
    moe_gguf_down_fallback: AtomicU64,
    moe_nvfp4_fused: AtomicU64,
    moe_quant_metal_afq_fused: AtomicU64,
    moe_quant_fallback: AtomicU64,

    qsa_dense_prefix_gpu_calls: AtomicU64,
    qsa_dense_prefix_tokens: AtomicU64,
    qsa_sparse_prefill_cuda_calls: AtomicU64,
    qsa_sparse_prefill_rocm_calls: AtomicU64,
    qsa_sparse_prefill_metal_calls: AtomicU64,
    qsa_sparse_prefill_dsl_calls: AtomicU64,
    qsa_sparse_prefill_cpu_fallback_calls: AtomicU64,
    qsa_sparse_prefill_tokens: AtomicU64,
    qsa_gpu_to_cpu_syncs: AtomicU64,
    qsa_decode_graph_steps: AtomicU64,
    qsa_decode_eager_steps: AtomicU64,

    decode_graph_captures: AtomicU64,
    decode_graph_replays: AtomicU64,
    decode_graph_evictions: AtomicU64,
    decode_graph_personalized_replays: AtomicU64,
    decode_fallback_disabled_or_unsupported: AtomicU64,
    decode_fallback_draft_hiddens: AtomicU64,
    decode_fallback_offset_zero: AtomicU64,
    decode_fallback_batch_gt_1: AtomicU64,
    decode_fallback_mtp: AtomicU64,
    decode_fallback_adapter_or_delta: AtomicU64,
    decode_fallback_contextual_memory_gate: AtomicU64,
    decode_fallback_value_proj_delta: AtomicU64,
    decode_fallback_lsa_active: AtomicU64,
    decode_fallback_prefill_or_cached: AtomicU64,
    decode_fallback_fp8_kv_warmup: AtomicU64,
    decode_fallback_capture_denied: AtomicU64,
    decode_fallback_capture_failed: AtomicU64,
    decode_fallback_other: AtomicU64,
}

impl AtomicZen7PerfCounters {
    const fn new() -> Self {
        Self {
            moe_gguf_gate_up_silu_fused: AtomicU64::new(0),
            moe_gguf_gate_up_fallback: AtomicU64::new(0),
            moe_gguf_down_weighted_combine_fused: AtomicU64::new(0),
            moe_gguf_down_fallback: AtomicU64::new(0),
            moe_nvfp4_fused: AtomicU64::new(0),
            moe_quant_metal_afq_fused: AtomicU64::new(0),
            moe_quant_fallback: AtomicU64::new(0),
            qsa_dense_prefix_gpu_calls: AtomicU64::new(0),
            qsa_dense_prefix_tokens: AtomicU64::new(0),
            qsa_sparse_prefill_cuda_calls: AtomicU64::new(0),
            qsa_sparse_prefill_rocm_calls: AtomicU64::new(0),
            qsa_sparse_prefill_metal_calls: AtomicU64::new(0),
            qsa_sparse_prefill_dsl_calls: AtomicU64::new(0),
            qsa_sparse_prefill_cpu_fallback_calls: AtomicU64::new(0),
            qsa_sparse_prefill_tokens: AtomicU64::new(0),
            qsa_gpu_to_cpu_syncs: AtomicU64::new(0),
            qsa_decode_graph_steps: AtomicU64::new(0),
            qsa_decode_eager_steps: AtomicU64::new(0),
            decode_graph_captures: AtomicU64::new(0),
            decode_graph_replays: AtomicU64::new(0),
            decode_graph_evictions: AtomicU64::new(0),
            decode_graph_personalized_replays: AtomicU64::new(0),
            decode_fallback_disabled_or_unsupported: AtomicU64::new(0),
            decode_fallback_draft_hiddens: AtomicU64::new(0),
            decode_fallback_offset_zero: AtomicU64::new(0),
            decode_fallback_batch_gt_1: AtomicU64::new(0),
            decode_fallback_mtp: AtomicU64::new(0),
            decode_fallback_adapter_or_delta: AtomicU64::new(0),
            decode_fallback_contextual_memory_gate: AtomicU64::new(0),
            decode_fallback_value_proj_delta: AtomicU64::new(0),
            decode_fallback_lsa_active: AtomicU64::new(0),
            decode_fallback_prefill_or_cached: AtomicU64::new(0),
            decode_fallback_fp8_kv_warmup: AtomicU64::new(0),
            decode_fallback_capture_denied: AtomicU64::new(0),
            decode_fallback_capture_failed: AtomicU64::new(0),
            decode_fallback_other: AtomicU64::new(0),
        }
    }
}

static COUNTERS: AtomicZen7PerfCounters = AtomicZen7PerfCounters::new();

/// Captures a snapshot of all global Zen 7 performance and dispatch counters.
pub fn snapshot() -> Zen7PerfSnapshot {
    let r = Ordering::Relaxed;
    Zen7PerfSnapshot {
        moe_gguf_gate_up_silu_fused: COUNTERS.moe_gguf_gate_up_silu_fused.load(r),
        moe_gguf_gate_up_fallback: COUNTERS.moe_gguf_gate_up_fallback.load(r),
        moe_gguf_down_weighted_combine_fused: COUNTERS.moe_gguf_down_weighted_combine_fused.load(r),
        moe_gguf_down_fallback: COUNTERS.moe_gguf_down_fallback.load(r),
        moe_nvfp4_fused: COUNTERS.moe_nvfp4_fused.load(r),
        moe_quant_metal_afq_fused: COUNTERS.moe_quant_metal_afq_fused.load(r),
        moe_quant_fallback: COUNTERS.moe_quant_fallback.load(r),

        qsa_dense_prefix_gpu_calls: COUNTERS.qsa_dense_prefix_gpu_calls.load(r),
        qsa_dense_prefix_tokens: COUNTERS.qsa_dense_prefix_tokens.load(r),
        qsa_sparse_prefill_cuda_calls: COUNTERS.qsa_sparse_prefill_cuda_calls.load(r),
        qsa_sparse_prefill_rocm_calls: COUNTERS.qsa_sparse_prefill_rocm_calls.load(r),
        qsa_sparse_prefill_metal_calls: COUNTERS.qsa_sparse_prefill_metal_calls.load(r),
        qsa_sparse_prefill_dsl_calls: COUNTERS.qsa_sparse_prefill_dsl_calls.load(r),
        qsa_sparse_prefill_cpu_fallback_calls: COUNTERS
            .qsa_sparse_prefill_cpu_fallback_calls
            .load(r),
        qsa_sparse_prefill_tokens: COUNTERS.qsa_sparse_prefill_tokens.load(r),
        qsa_gpu_to_cpu_syncs: COUNTERS.qsa_gpu_to_cpu_syncs.load(r),
        qsa_decode_graph_steps: COUNTERS.qsa_decode_graph_steps.load(r),
        qsa_decode_eager_steps: COUNTERS.qsa_decode_eager_steps.load(r),

        decode_graph_captures: COUNTERS.decode_graph_captures.load(r),
        decode_graph_replays: COUNTERS.decode_graph_replays.load(r),
        decode_graph_evictions: COUNTERS.decode_graph_evictions.load(r),
        decode_graph_personalized_replays: COUNTERS.decode_graph_personalized_replays.load(r),
        decode_fallback_disabled_or_unsupported: COUNTERS
            .decode_fallback_disabled_or_unsupported
            .load(r),
        decode_fallback_draft_hiddens: COUNTERS.decode_fallback_draft_hiddens.load(r),
        decode_fallback_offset_zero: COUNTERS.decode_fallback_offset_zero.load(r),
        decode_fallback_batch_gt_1: COUNTERS.decode_fallback_batch_gt_1.load(r),
        decode_fallback_mtp: COUNTERS.decode_fallback_mtp.load(r),
        decode_fallback_adapter_or_delta: COUNTERS.decode_fallback_adapter_or_delta.load(r),
        decode_fallback_contextual_memory_gate: COUNTERS
            .decode_fallback_contextual_memory_gate
            .load(r),
        decode_fallback_value_proj_delta: COUNTERS.decode_fallback_value_proj_delta.load(r),
        decode_fallback_lsa_active: COUNTERS.decode_fallback_lsa_active.load(r),
        decode_fallback_prefill_or_cached: COUNTERS.decode_fallback_prefill_or_cached.load(r),
        decode_fallback_fp8_kv_warmup: COUNTERS.decode_fallback_fp8_kv_warmup.load(r),
        decode_fallback_capture_denied: COUNTERS.decode_fallback_capture_denied.load(r),
        decode_fallback_capture_failed: COUNTERS.decode_fallback_capture_failed.load(r),
        decode_fallback_other: COUNTERS.decode_fallback_other.load(r),
    }
}

/// Resets all global Zen 7 performance counters to zero (useful for isolated tests/benchmarks).
pub fn reset() {
    let r = Ordering::Relaxed;
    COUNTERS.moe_gguf_gate_up_silu_fused.store(0, r);
    COUNTERS.moe_gguf_gate_up_fallback.store(0, r);
    COUNTERS.moe_gguf_down_weighted_combine_fused.store(0, r);
    COUNTERS.moe_gguf_down_fallback.store(0, r);
    COUNTERS.moe_nvfp4_fused.store(0, r);
    COUNTERS.moe_quant_metal_afq_fused.store(0, r);
    COUNTERS.moe_quant_fallback.store(0, r);
    COUNTERS.qsa_dense_prefix_gpu_calls.store(0, r);
    COUNTERS.qsa_dense_prefix_tokens.store(0, r);
    COUNTERS.qsa_sparse_prefill_cuda_calls.store(0, r);
    COUNTERS.qsa_sparse_prefill_rocm_calls.store(0, r);
    COUNTERS.qsa_sparse_prefill_metal_calls.store(0, r);
    COUNTERS.qsa_sparse_prefill_dsl_calls.store(0, r);
    COUNTERS.qsa_sparse_prefill_cpu_fallback_calls.store(0, r);
    COUNTERS.qsa_sparse_prefill_tokens.store(0, r);
    COUNTERS.qsa_gpu_to_cpu_syncs.store(0, r);
    COUNTERS.qsa_decode_graph_steps.store(0, r);
    COUNTERS.qsa_decode_eager_steps.store(0, r);
    COUNTERS.decode_graph_captures.store(0, r);
    COUNTERS.decode_graph_replays.store(0, r);
    COUNTERS.decode_graph_evictions.store(0, r);
    COUNTERS.decode_graph_personalized_replays.store(0, r);
    COUNTERS
        .decode_fallback_disabled_or_unsupported
        .store(0, r);
    COUNTERS.decode_fallback_draft_hiddens.store(0, r);
    COUNTERS.decode_fallback_offset_zero.store(0, r);
    COUNTERS.decode_fallback_batch_gt_1.store(0, r);
    COUNTERS.decode_fallback_mtp.store(0, r);
    COUNTERS.decode_fallback_adapter_or_delta.store(0, r);
    COUNTERS.decode_fallback_contextual_memory_gate.store(0, r);
    COUNTERS.decode_fallback_value_proj_delta.store(0, r);
    COUNTERS.decode_fallback_lsa_active.store(0, r);
    COUNTERS.decode_fallback_prefill_or_cached.store(0, r);
    COUNTERS.decode_fallback_fp8_kv_warmup.store(0, r);
    COUNTERS.decode_fallback_capture_denied.store(0, r);
    COUNTERS.decode_fallback_capture_failed.store(0, r);
    COUNTERS.decode_fallback_other.store(0, r);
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
