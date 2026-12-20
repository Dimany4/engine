#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

//! Native Unlimited QSA Sliding Window Attention (`QSA-SW`) with Pinned Attention Sinks,
//! Bounded Evicted-Landmark Top-K Tier, Relative Cache-Slot RoPE Re-Indexing, and
//! Online Eviction Absorption Hooks.
//!
//! Designed so **Zen 7** (zero-retrain drop-in), **Zen 8**, and **Satori** can run **unlimited
//! context in strictly constant `O(1)` memory** instead of OOMing at 1M+ tokens:
//!
//! - **Pinned Attention Sinks (`0..sink_tokens`)**: keeps the initial attention-sink tokens
//!   permanently resident without ever evicting or overwriting them.
//! - **Hot Sliding Window (`window_size`)**: fixed-capacity circular ring buffer holding the most
//!   recent tokens with zero shifting and zero steady-state allocations.
//! - **Bounded Evicted-Landmark Tier (`landmark_budget`)**: whenever the hot window overflows,
//!   contiguous blocks of `block_size` evicted tokens are compressed into salience-weighted
//!   [`EvictedLandmark`] entries (unit-normalized routing centroid + scale-preserving key +
//!   importance-weighted value + logical span `[start_pos..end_pos]`), strictly capped at
//!   `landmark_budget` slots via FIFO or importance-weighted eviction.
//! - **StreamingLLM-Style Relative RoPE Re-Indexing (`rope_reindex`)**: assigns contiguous bounded
//!   cache-slot positions in `[0, sink_tokens + top_k_landmarks + window_size)` to `[Sinks] ∪
//!   [Top-K Evicted Landmarks] ∪ [Hot Sliding Window]` and to queries so frozen Zen 7 weights
//!   never encounter out-of-distribution RoPE positions even at 1M–10M+ logical tokens.
//! - **Online Eviction Stream Hook ([`EvictionAbsorber`])**: delivers every contiguous evicted
//!   [`EvictedKvBlock`] intact (zero dropped tokens) before compression so **Zen 8** and
//!   **Satori** can plug nonlinear TTT fast-weight absorption directly into the exact same
//!   eviction stream.
//!
//! **100% Opt-In:** Disabled by default (`None` globally and on [`crate::attention::LsaConfig`]).
//! When disabled, standard Zen 7 / QSA / LSA / SDPA execution paths remain bit-identical.

use std::sync::{Arc, OnceLock, RwLock};

use hanzo_ml::{DType, Device, Result, Tensor};
use serde::{Deserialize, Serialize};

use crate::attention::SdpaParams;
use crate::kv_cache::sparse_tier::Zen7ArchDims;
use crate::kv_cache::ttt_absorber::{
    fuse_qsa_and_ttt_detailed, KaiFusionConfig, TttAbsorberConfig, TttEvictionAbsorber,
};

const NORM_EPS: f32 = 1e-12;
const SALIENCE_SOFTMAX_BETA: f32 = 2.0;

/// Policy governing which existing landmark is evicted once `landmarks.len() == landmark_budget`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LandmarkEvictionPolicy {
    /// Strict chronological FIFO ring eviction (oldest landmark evicted first).
    Fifo,
    /// Retain high-salience and frequently retrieved landmarks; tie-break by evicting oldest.
    #[default]
    ImportanceWeighted,
}

/// Opt-in configuration for Unlimited QSA Sliding Window Attention (`QSA-SW`).
///
/// Total stored KV slots per layer is strictly bounded by:
/// `sink_tokens + window_size + landmark_budget` (`O(1)` regardless of `total_tokens_seen`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct UnlimitedQsaConfig {
    /// Pinned attention-sink tokens at logical positions `0..sink_tokens` (default `16`).
    pub sink_tokens: usize,
    /// Hot sliding-window local KV capacity `W` (default `8192`).
    pub window_size: usize,
    /// Maximum number of compressed evicted landmarks retained in `O(1)` memory (`L`, default `1024`).
    pub landmark_budget: usize,
    /// Number of consecutive evicted tokens compressed into one [`EvictedLandmark`] (default `64`).
    pub block_size: usize,
    /// Number of highest-scoring evicted landmarks retrieved per query via QSA routing (default `64`).
    pub top_k_landmarks: usize,
    /// Enable StreamingLLM-style relative cache-slot RoPE re-indexing so frozen Zen 7 weights
    /// never see out-of-distribution RoPE positions even at 1M–10M+ logical tokens (default `true`).
    pub rope_reindex: bool,
    /// RoPE base frequency used for relative cache-slot re-indexing (Zen 7 default `10_000_000.0`).
    pub rope_theta: f32,
    /// Number of prefix dimensions rotated by RoPE (`0` rotates full `head_dim`; Zen 7 uses `64`
    /// for `head_dim = 256` with `partial_rotary_factor = 0.25`).
    pub rotary_dim: usize,
    /// Eviction policy when the bounded landmark pool reaches `landmark_budget`.
    pub landmark_eviction_policy: LandmarkEvictionPolicy,
}

impl Default for UnlimitedQsaConfig {
    fn default() -> Self {
        Self::zen7_default()
    }
}

fn global_unlimited_qsa_slot() -> &'static RwLock<Option<Arc<UnlimitedQsaConfig>>> {
    static GLOBAL_UNLIMITED_QSA: OnceLock<RwLock<Option<Arc<UnlimitedQsaConfig>>>> =
        OnceLock::new();
    // 100% opt-in: default OFF (`None`) so baseline Zen 7 / QSA / LSA / SDPA is bit-identical.
    GLOBAL_UNLIMITED_QSA.get_or_init(|| RwLock::new(None))
}

impl UnlimitedQsaConfig {
    /// Zen 7 35B-A3B optimized preset (`sink_tokens=16`, `window_size=8192`,
    /// `landmark_budget=1024`, `block_size=64`, `top_k_landmarks=64`, `rope_reindex=true`,
    /// `rotary_dim=64`, `rope_theta=10_000_000.0`).
    pub fn zen7_default() -> Self {
        Self {
            sink_tokens: 16,
            window_size: 8_192,
            landmark_budget: 1_024,
            block_size: 64,
            top_k_landmarks: 64,
            rope_reindex: true,
            rope_theta: 10_000_000.0,
            rotary_dim: 64,
            landmark_eviction_policy: LandmarkEvictionPolicy::ImportanceWeighted,
        }
    }

    /// Zen 7 preset with a custom hot sliding-window size `W`.
    pub fn zen7_window(window_size: usize) -> Self {
        Self::zen7_default().with_window_size(window_size)
    }

    pub fn with_sink_tokens(mut self, sink_tokens: usize) -> Self {
        self.sink_tokens = sink_tokens;
        self
    }

    pub fn with_window_size(mut self, window_size: usize) -> Self {
        self.window_size = window_size;
        self
    }

    pub fn with_landmark_budget(mut self, landmark_budget: usize) -> Self {
        self.landmark_budget = landmark_budget;
        self
    }

    pub fn with_block_size(mut self, block_size: usize) -> Self {
        self.block_size = block_size;
        self
    }

    pub fn with_top_k_landmarks(mut self, top_k_landmarks: usize) -> Self {
        self.top_k_landmarks = top_k_landmarks;
        self
    }

    pub fn with_rope_reindex(mut self, rope_reindex: bool) -> Self {
        self.rope_reindex = rope_reindex;
        self
    }

    pub fn with_rope_theta(mut self, rope_theta: f32) -> Self {
        self.rope_theta = rope_theta;
        self
    }

    pub fn with_rotary_dim(mut self, rotary_dim: usize) -> Self {
        self.rotary_dim = rotary_dim;
        self
    }

    pub fn with_eviction_policy(mut self, policy: LandmarkEvictionPolicy) -> Self {
        self.landmark_eviction_policy = policy;
        self
    }

    /// Validate configuration invariants before installing or allocating a cache.
    pub fn validate(&self) -> std::result::Result<(), String> {
        if self.window_size == 0 || self.window_size > 262_144 {
            return Err(format!(
                "unlimited_qsa.window_size must be in 1..=262144, got {}",
                self.window_size
            ));
        }
        if self.sink_tokens > 4_096 {
            return Err(format!(
                "unlimited_qsa.sink_tokens must be <= 4096, got {}",
                self.sink_tokens
            ));
        }
        if self.landmark_budget > 65_536 {
            return Err(format!(
                "unlimited_qsa.landmark_budget must be <= 65536, got {}",
                self.landmark_budget
            ));
        }
        if self.block_size == 0 || self.block_size > self.window_size {
            return Err(format!(
                "unlimited_qsa.block_size must be in 1..=window_size ({}), got {}",
                self.window_size, self.block_size
            ));
        }
        if self.top_k_landmarks > 65_536 {
            return Err(format!(
                "unlimited_qsa.top_k_landmarks must be <= 65536, got {}",
                self.top_k_landmarks
            ));
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 1.0 {
            return Err(format!(
                "unlimited_qsa.rope_theta must be finite and > 1.0, got {}",
                self.rope_theta
            ));
        }
        if self.rotary_dim % 2 != 0 || self.rotary_dim > 2_048 {
            return Err(format!(
                "unlimited_qsa.rotary_dim must be an even integer in 0..=2048, got {}",
                self.rotary_dim
            ));
        }
        Ok(())
    }

    /// Exact `O(1)` upper bound on stored KV slots per attention layer:
    /// `sink_tokens + window_size + landmark_budget`.
    #[inline]
    pub const fn max_stored_slots(&self) -> usize {
        self.sink_tokens + self.window_size + self.landmark_budget
    }

    /// Exact `O(1)` upper bound on active KV slots assembled for a single attention call (and
    /// exclusive upper bound on relative RoPE cache-slot positions when `rope_reindex == true`):
    /// `sink_tokens + min(top_k_landmarks, landmark_budget) + window_size`.
    #[inline]
    pub const fn max_active_slots(&self) -> usize {
        let effective_k = if self.top_k_landmarks < self.landmark_budget {
            self.top_k_landmarks
        } else {
            self.landmark_budget
        };
        self.sink_tokens + effective_k + self.window_size
    }

    /// Install an engine-wide opt-in `UnlimitedQsaConfig`.
    pub fn install(self) {
        if let Ok(mut guard) = global_unlimited_qsa_slot().write() {
            *guard = Some(Arc::new(self));
        }
    }

    /// Clear the engine-wide `UnlimitedQsaConfig`, returning to baseline attention (`None`).
    pub fn clear() {
        if let Ok(mut guard) = global_unlimited_qsa_slot().write() {
            *guard = None;
        }
    }

    /// Read the active engine-wide `UnlimitedQsaConfig`, if installed (`None` by default).
    pub fn global() -> Option<Arc<Self>> {
        global_unlimited_qsa_slot().read().ok()?.clone()
    }
}

/// A contiguous block of raw `(K, V)` tokens evicted from the hot sliding window.
///
/// Delivered intact (zero dropped tokens) to any registered [`EvictionAbsorber`] so **Zen 8**
/// and **Satori** can feed evicted context directly into online nonlinear TTT fast weights.
#[derive(Clone, Debug)]
pub struct EvictedKvBlock {
    /// Attention layer index owning this cache.
    pub layer_idx: usize,
    /// Inclusive logical start position in the infinite token stream.
    pub start_pos: usize,
    /// Exclusive logical end position (`end_pos - start_pos == token_count`).
    pub end_pos: usize,
    /// Number of evicted tokens in this block.
    pub token_count: usize,
    /// Number of KV heads per token.
    pub num_kv_heads: usize,
    /// Head dimension.
    pub head_dim: usize,
    /// Row-major `[token_count, num_kv_heads, head_dim]` evicted keys (f32).
    pub keys: Vec<f32>,
    /// Row-major `[token_count, num_kv_heads, head_dim]` evicted values (f32).
    pub values: Vec<f32>,
}

impl EvictedKvBlock {
    /// Materialize this evicted block's `(K, V)` as `[1, num_kv_heads, token_count, head_dim]`
    /// tensors on `device`.
    pub fn to_tensors(&self, device: &Device) -> Result<(Tensor, Tensor)> {
        let mut k_htd = vec![0.0f32; self.num_kv_heads * self.token_count * self.head_dim];
        let mut v_htd = vec![0.0f32; self.num_kv_heads * self.token_count * self.head_dim];
        let stride = self.num_kv_heads * self.head_dim;
        for t in 0..self.token_count {
            for h in 0..self.num_kv_heads {
                let src_off = t * stride + h * self.head_dim;
                let dst_off = (h * self.token_count + t) * self.head_dim;
                k_htd[dst_off..dst_off + self.head_dim]
                    .copy_from_slice(&self.keys[src_off..src_off + self.head_dim]);
                v_htd[dst_off..dst_off + self.head_dim]
                    .copy_from_slice(&self.values[src_off..src_off + self.head_dim]);
            }
        }
        let shape = (1, self.num_kv_heads, self.token_count, self.head_dim);
        Ok((
            Tensor::from_vec(k_htd, shape, device)?,
            Tensor::from_vec(v_htd, shape, device)?,
        ))
    }
}

/// Online eviction-stream hook for **Zen 8** & **Satori** fast-weight / TTT memory absorbers.
///
/// Every token evicted from [`UnlimitedQsaCache`]'s hot sliding window is delivered in exact
/// chronological order via [`EvictionAbsorber::absorb_evicted_block`] with zero dropped tokens.
pub trait EvictionAbsorber: Send + Sync {
    fn absorb_evicted_block(&mut self, block: &EvictedKvBlock);
}

/// Zero-overhead no-op eviction absorber.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoopEvictionAbsorber;

impl EvictionAbsorber for NoopEvictionAbsorber {
    #[inline]
    fn absorb_evicted_block(&mut self, _block: &EvictedKvBlock) {}
}

/// Compressed evicted block stored in the bounded landmark tier.
///
/// Compresses `end_pos - start_pos` evicted tokens into a single KV slot (`[num_kv_heads, head_dim]`)
/// plus a unit-normalized QSA routing centroid so memory never grows linearly with sequence length.
#[derive(Clone, Debug)]
pub struct EvictedLandmark {
    /// Inclusive logical start token position covered by this landmark.
    pub start_pos: usize,
    /// Exclusive logical end token position covered by this landmark.
    pub end_pos: usize,
    /// Unit-normalized routing centroid key per KV head: `[num_kv_heads * head_dim]`.
    pub routing_key: Vec<f32>,
    /// Scale-preserving representative attention key per KV head: `[num_kv_heads * head_dim]`.
    pub key: Vec<f32>,
    /// Salience-weighted representative attention value per KV head: `[num_kv_heads * head_dim]`.
    pub value: Vec<f32>,
    /// Peak block salience score used for importance-weighted pool retention.
    pub salience: f32,
    /// Number of times this landmark won Top-K routing.
    pub retrieval_hits: u64,
    /// Monotonic query step when this landmark was last retrieved.
    pub last_hit_step: u64,
}

impl EvictedLandmark {
    /// Number of logical tokens compressed into this landmark.
    #[inline]
    pub const fn span_len(&self) -> usize {
        self.end_pos.saturating_sub(self.start_pos)
    }

    /// Retention score used by [`LandmarkEvictionPolicy::ImportanceWeighted`].
    #[inline]
    pub fn retention_score(&self) -> f32 {
        self.salience * (1.0 + (self.retrieval_hits as f32).ln_1p())
    }
}

/// Assembled bounded active KV view for a query:
/// `[Sinks] ∪ [Top-K Evicted Landmarks] ∪ [Hot Sliding Window]`.
#[derive(Clone, Debug)]
pub struct ActiveKvView {
    /// Active keys: `[1, num_kv_heads, active_len, head_dim]`.
    pub k: Tensor,
    /// Active values: `[1, num_kv_heads, active_len, head_dim]`.
    pub v: Tensor,
    /// Effective RoPE position assigned to each slot in `0..active_len`.
    /// When `rope_reindex == true`, strictly equals `[0, 1, ..., active_len - 1]`.
    pub rope_positions: Vec<usize>,
    /// Original logical stream position represented by each slot (for diagnostics / provenance).
    pub logical_positions: Vec<usize>,
    /// Indices into `UnlimitedQsaCache::landmarks()` selected in chronological order.
    pub selected_landmark_indices: Vec<usize>,
    /// Number of pinned sink slots at the prefix of the active view.
    pub sink_count: usize,
    /// Number of retrieved evicted landmark slots in the middle of the active view.
    pub landmark_count: usize,
    /// Number of hot sliding-window slots at the suffix of the active view.
    pub window_count: usize,
}

impl ActiveKvView {
    #[inline]
    pub fn active_len(&self) -> usize {
        self.sink_count + self.landmark_count + self.window_count
    }
}

/// Output and routing diagnostics of [`UnlimitedQsaCache::attend_unlimited_qsa`].
#[derive(Clone, Debug)]
pub struct UnlimitedQsaAttentionOutput {
    /// Attention output tensor `[1, num_q_heads, q_len, head_dim]` in query's dtype.
    pub output: Tensor,
    /// The bounded active KV view attended by this step.
    pub active_view: ActiveKvView,
    /// Effective RoPE positions assigned to the query rows `0..q_len`.
    pub q_rope_positions: Vec<usize>,
    /// Mean softmax attention weight directed to pinned sink slots.
    pub sink_attn_mass: f32,
    /// Mean softmax attention weight directed to Top-K evicted landmarks.
    pub landmark_attn_mass: f32,
    /// Mean softmax attention weight directed to hot sliding-window slots.
    pub window_attn_mass: f32,
}

/// Output and calibrated Kai confidence diagnostics of
/// [`UnlimitedQsaCache::attend_unlimited_qsa_with_ttt`].
#[derive(Clone, Debug)]
pub struct TttFusedAttentionOutput {
    /// Calibrated Kai-fused output `[1, num_q_heads, q_len, head_dim]` in query's dtype.
    pub output: Tensor,
    /// Pure QSA-SW attention output `[1, num_q_heads, q_len, head_dim]` in query's dtype.
    pub qsa_output: Tensor,
    /// Pure TTT fast-weight recall output `[1, num_q_heads, q_len, head_dim]` in query's dtype.
    pub ttt_output: Tensor,
    /// Bounded active KV view attended by the QSA-SW branch.
    pub active_view: ActiveKvView,
    /// Maximum cosine similarity between query and any active landmark or sliding-window key.
    pub landmark_max_sim: f32,
    /// Effective TTT surprise supplied to calibrated Kai fusion.
    pub ttt_surprise: f32,
    /// Mean Kai fusion weight `alpha_ttt in [0.0, 1.0]` applied across query rows.
    pub kai_ttt_weight: f32,
}

/// Apply split-half (NeoX / partial-rotary prefix) RoPE rotation in place to a single head vector.
///
/// Rotates `vec[0..effective_rot_dim]` where `effective_rot_dim = rotary_dim.min(vec.len())`
/// (or full `vec.len()` if `rotary_dim == 0`), leaving the remaining unrotated tail intact.
/// Passing `inverse = true` computes the exact orthogonal inverse `R(pos)^T`.
#[inline]
pub fn apply_rope_in_place(
    vec: &mut [f32],
    pos: usize,
    rotary_dim: usize,
    rope_theta: f32,
    inverse: bool,
) {
    let dim = if rotary_dim == 0 {
        vec.len()
    } else {
        rotary_dim.min(vec.len())
    };
    let half = dim / 2;
    if half == 0 || pos == 0 {
        return;
    }
    let pos_f = pos as f64;
    let theta_f = f64::from(rope_theta);
    let dim_f = (half * 2) as f64;
    for i in 0..half {
        let exponent = (2 * i) as f64 / dim_f;
        let inv_freq = 1.0 / theta_f.powf(exponent);
        let angle = pos_f * inv_freq;
        let (sin_v, cos_v) = angle.sin_cos();
        let sin_f = if inverse {
            -(sin_v as f32)
        } else {
            sin_v as f32
        };
        let cos_f = cos_v as f32;
        let x0 = vec[i];
        let x1 = vec[i + half];
        vec[i] = x0 * cos_f - x1 * sin_f;
        vec[i + half] = x0 * sin_f + x1 * cos_f;
    }
}

/// Exact inverse of [`apply_rope_in_place`].
#[inline]
pub fn unrotate_rope_in_place(vec: &mut [f32], pos: usize, rotary_dim: usize, rope_theta: f32) {
    apply_rope_in_place(vec, pos, rotary_dim, rope_theta, true);
}

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        sum += x * y;
    }
    sum
}

#[inline]
fn l2_norm_f32(a: &[f32]) -> f32 {
    dot_f32(a, a).sqrt()
}

/// Compress an evicted block of raw `(K, V)` tokens into one [`EvictedLandmark`].
///
/// Uses per-head salience weighting (`||k_t||_2 + ||k_t - mu_k||_2`, softmax-sharpened when
/// variance is non-trivial and smoothly collapsing to the uniform block mean on homogeneous
/// blocks) so a salient needle token inside an evicted block is preserved in BOTH the normalized
/// routing centroid and the scale-preserving `(key, value)` slot without drowning in filler noise.
fn compress_evicted_block_to_landmark(block: &EvictedKvBlock) -> EvictedLandmark {
    let n = block.token_count.max(1);
    let h_kv = block.num_kv_heads;
    let d = block.head_dim;
    let stride = h_kv * d;

    let mut routing_key = vec![0.0f32; stride];
    let mut key = vec![0.0f32; stride];
    let mut value = vec![0.0f32; stride];
    let mut max_block_salience = 0.0f32;

    let mut mean_k = vec![0.0f32; d];
    let mut raw_salience = vec![0.0f32; n];
    let mut weights = vec![0.0f32; n];

    for h in 0..h_kv {
        mean_k.fill(0.0);
        let mut mean_norm = 0.0f32;
        for t in 0..n {
            let off = t * stride + h * d;
            let kt = &block.keys[off..off + d];
            mean_norm += l2_norm_f32(kt);
            for j in 0..d {
                mean_k[j] += kt[j];
            }
        }
        let inv_n = 1.0 / (n as f32);
        mean_norm *= inv_n;
        for m in &mut mean_k {
            *m *= inv_n;
        }

        let mut u_sum = 0.0f32;
        for t in 0..n {
            let off = t * stride + h * d;
            let kt = &block.keys[off..off + d];
            let norm_t = l2_norm_f32(kt);
            let mut resid_sq = 0.0f32;
            for j in 0..d {
                let diff = kt[j] - mean_k[j];
                resid_sq += diff * diff;
            }
            let u_t = norm_t + resid_sq.sqrt();
            raw_salience[t] = u_t;
            u_sum += u_t;
            if u_t > max_block_salience {
                max_block_salience = u_t;
            }
        }
        let u_mean = u_sum * inv_n;
        let mut var_sum = 0.0f32;
        for &u in &raw_salience {
            let du = u - u_mean;
            var_sum += du * du;
        }
        let u_std = (var_sum * inv_n).sqrt();

        if n == 1 || u_std <= 1e-5 * u_mean.max(1.0) {
            weights.fill(inv_n);
        } else {
            let mut max_logit = f32::NEG_INFINITY;
            for t in 0..n {
                let z = ((raw_salience[t] - u_mean) / u_std).clamp(-20.0, 20.0);
                let logit = SALIENCE_SOFTMAX_BETA * z;
                weights[t] = logit;
                if logit > max_logit {
                    max_logit = logit;
                }
            }
            let mut w_sum = 0.0f32;
            for w in &mut weights {
                *w = (*w - max_logit).exp();
                w_sum += *w;
            }
            let inv_w = if w_sum > NORM_EPS { 1.0 / w_sum } else { inv_n };
            for w in &mut weights {
                *w *= inv_w;
            }
        }

        let dst_off = h * d;
        let k_out = &mut key[dst_off..dst_off + d];
        let v_out = &mut value[dst_off..dst_off + d];
        for t in 0..n {
            let w = weights[t];
            let src_off = t * stride + h * d;
            let kt = &block.keys[src_off..src_off + d];
            let vt = &block.values[src_off..src_off + d];
            for j in 0..d {
                k_out[j] += w * kt[j];
                v_out[j] += w * vt[j];
            }
        }

        let rep_norm = l2_norm_f32(k_out);
        let r_out = &mut routing_key[dst_off..dst_off + d];
        if rep_norm > NORM_EPS {
            let inv_norm = 1.0 / rep_norm;
            for j in 0..d {
                r_out[j] = k_out[j] * inv_norm;
            }
            // Keep landmark attention-key magnitude comparable to un-compressed tokens so
            // frozen Zen 7 softmax logits do not systematically under-weight evicted landmarks.
            if mean_norm > rep_norm {
                let rescale = mean_norm / rep_norm;
                for x in k_out.iter_mut() {
                    *x *= rescale;
                }
            }
        }
    }

    EvictedLandmark {
        start_pos: block.start_pos,
        end_pos: block.end_pos,
        routing_key,
        key,
        value,
        salience: max_block_salience,
        retrieval_hits: 0,
        last_hit_step: 0,
    }
}

/// Constant `O(1)` memory streaming KV cache with Pinned Attention Sinks, Hot Sliding Window,
/// Bounded Evicted-Landmark Top-K Tier, Relative RoPE Re-Indexing, and Online Eviction Hook.
pub struct UnlimitedQsaCache {
    config: UnlimitedQsaConfig,
    layer_idx: usize,
    num_kv_heads: usize,
    head_dim: usize,

    // 1. Pinned Attention Sinks (`<= config.sink_tokens`)
    sink_k: Vec<f32>,
    sink_v: Vec<f32>,
    sink_positions: Vec<usize>,
    sink_len: usize,

    // 2. Fixed-capacity Hot Sliding Window Ring Buffer (`== config.window_size`)
    window_k: Vec<f32>,
    window_v: Vec<f32>,
    window_positions: Vec<usize>,
    window_head: usize,
    window_len: usize,

    // 3. Bounded Evicted-Landmark Tier (`<= config.landmark_budget`)
    landmarks: Vec<EvictedLandmark>,

    // Stream counters
    total_tokens_seen: usize,
    total_evicted_tokens: usize,
    total_landmarks_created: u64,
    total_landmarks_evicted: u64,
    query_steps: u64,

    // Optional Zen 8 / Satori online TTT fast-weight eviction absorber
    absorber: Option<Box<dyn EvictionAbsorber>>,
    // Optional native Zen 8 / Satori TTT fast-weight absorber attached via `with_ttt_absorber`
    ttt_absorber: Option<TttEvictionAbsorber>,
}

impl std::fmt::Debug for UnlimitedQsaCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("UnlimitedQsaCache")
            .field("config", &self.config)
            .field("layer_idx", &self.layer_idx)
            .field("num_kv_heads", &self.num_kv_heads)
            .field("head_dim", &self.head_dim)
            .field("sink_len", &self.sink_len)
            .field("window_len", &self.window_len)
            .field("landmarks_len", &self.landmarks.len())
            .field("total_tokens_seen", &self.total_tokens_seen)
            .field("total_evicted_tokens", &self.total_evicted_tokens)
            .field("has_absorber", &self.absorber.is_some())
            .field("has_ttt_absorber", &self.ttt_absorber.is_some())
            .finish()
    }
}

impl UnlimitedQsaCache {
    /// Allocate a new constant-`O(1)`-memory [`UnlimitedQsaCache`] for one attention layer.
    pub fn new(config: UnlimitedQsaConfig, num_kv_heads: usize, head_dim: usize) -> Result<Self> {
        Self::new_for_layer(config, 0, num_kv_heads, head_dim)
    }

    /// Allocate a new constant-`O(1)`-memory [`UnlimitedQsaCache`] tagged with `layer_idx`.
    pub fn new_for_layer(
        config: UnlimitedQsaConfig,
        layer_idx: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> Result<Self> {
        config.validate().map_err(hanzo_ml::Error::Msg)?;
        if num_kv_heads == 0 || head_dim == 0 {
            hanzo_ml::bail!(
                "UnlimitedQsaCache requires positive num_kv_heads ({num_kv_heads}) and head_dim ({head_dim})"
            );
        }
        let stride = num_kv_heads * head_dim;
        Ok(Self {
            sink_k: vec![0.0f32; config.sink_tokens * stride],
            sink_v: vec![0.0f32; config.sink_tokens * stride],
            sink_positions: vec![0usize; config.sink_tokens],
            sink_len: 0,
            window_k: vec![0.0f32; config.window_size * stride],
            window_v: vec![0.0f32; config.window_size * stride],
            window_positions: vec![0usize; config.window_size],
            window_head: 0,
            window_len: 0,
            landmarks: Vec::with_capacity(config.landmark_budget),
            total_tokens_seen: 0,
            total_evicted_tokens: 0,
            total_landmarks_created: 0,
            total_landmarks_evicted: 0,
            query_steps: 0,
            absorber: None,
            ttt_absorber: None,
            config,
            layer_idx,
            num_kv_heads,
            head_dim,
        })
    }

    /// Convenience constructor for **Zen 8 / Satori** layers uniting [`UnlimitedQsaCache`] with a
    /// native Rust [`TttEvictionAbsorber`] that automatically absorbs every evicted KV block into
    /// `O(1)` CoW nonlinear fast weights.
    pub fn with_ttt_absorber(
        config: UnlimitedQsaConfig,
        layer_idx: usize,
        num_kv_heads: usize,
        head_dim: usize,
        ttt_config: TttAbsorberConfig,
    ) -> Result<Self> {
        let mut cache = Self::new_for_layer(config, layer_idx, num_kv_heads, head_dim)?;
        let absorber = TttEvictionAbsorber::new_for_layer(ttt_config, layer_idx)?;
        cache.ttt_absorber = Some(absorber);
        Ok(cache)
    }

    /// Attach a native [`TttEvictionAbsorber`] directly to this cache.
    pub fn attach_ttt_absorber(&mut self, absorber: TttEvictionAbsorber) {
        self.ttt_absorber = Some(absorber);
    }

    /// Borrow the attached native [`TttEvictionAbsorber`], if any.
    #[inline]
    pub fn ttt_absorber(&self) -> Option<&TttEvictionAbsorber> {
        self.ttt_absorber.as_ref()
    }

    /// Mutably borrow the attached native [`TttEvictionAbsorber`], if any.
    #[inline]
    pub fn ttt_absorber_mut(&mut self) -> Option<&mut TttEvictionAbsorber> {
        self.ttt_absorber.as_mut()
    }

    /// Detach and return the attached native [`TttEvictionAbsorber`], if any.
    pub fn take_ttt_absorber(&mut self) -> Option<TttEvictionAbsorber> {
        self.ttt_absorber.take()
    }

    /// Attach an [`EvictionAbsorber`] (e.g., Zen 8 / Satori TTT fast-weight absorber) to receive
    /// every contiguous block evicted from the hot sliding window.
    pub fn set_eviction_absorber(&mut self, absorber: Box<dyn EvictionAbsorber>) {
        self.absorber = Some(absorber);
    }

    /// Detach and return the currently registered [`EvictionAbsorber`], if any.
    pub fn take_eviction_absorber(&mut self) -> Option<Box<dyn EvictionAbsorber>> {
        self.absorber.take()
    }

    #[inline]
    pub fn config(&self) -> &UnlimitedQsaConfig {
        &self.config
    }

    #[inline]
    pub fn layer_idx(&self) -> usize {
        self.layer_idx
    }

    #[inline]
    pub fn num_kv_heads(&self) -> usize {
        self.num_kv_heads
    }

    #[inline]
    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    #[inline]
    pub fn sink_len(&self) -> usize {
        self.sink_len
    }

    #[inline]
    pub fn window_len(&self) -> usize {
        self.window_len
    }

    #[inline]
    pub fn landmark_len(&self) -> usize {
        self.landmarks.len()
    }

    #[inline]
    pub fn landmarks(&self) -> &[EvictedLandmark] {
        &self.landmarks
    }

    /// Total logical tokens streamed through this cache (may reach 100K, 1M, 10M+, unlimited).
    #[inline]
    pub fn total_tokens_seen(&self) -> usize {
        self.total_tokens_seen
    }

    /// Total logical tokens evicted out of the hot sliding window so far.
    #[inline]
    pub fn total_evicted_tokens(&self) -> usize {
        self.total_evicted_tokens
    }

    #[inline]
    pub fn total_landmarks_created(&self) -> u64 {
        self.total_landmarks_created
    }

    #[inline]
    pub fn total_landmarks_evicted(&self) -> u64 {
        self.total_landmarks_evicted
    }

    /// Number of currently occupied KV slots (`sink_len + window_len + landmark_len`),
    /// strictly bounded by [`allocated_slots`](Self::allocated_slots).
    #[inline]
    pub fn stored_slots(&self) -> usize {
        self.sink_len + self.window_len + self.landmarks.len()
    }

    /// Fixed `O(1)` allocated KV slot capacity for this cache:
    /// `sink_tokens + window_size + landmark_budget` (invariant for all `total_tokens_seen`).
    #[inline]
    pub fn allocated_slots(&self) -> usize {
        let stride = self.num_kv_heads * self.head_dim;
        let sink_cap = self.sink_k.len() / stride;
        let win_cap = self.window_k.len() / stride;
        let lm_cap = self.landmarks.capacity();
        sink_cap + win_cap + lm_cap
    }

    /// Fixed `O(1)` KV storage footprint in bytes (K + V across sinks, window, and landmark pool
    /// plus landmark routing centroids).
    #[inline]
    pub fn allocated_kv_bytes(&self) -> usize {
        let elem = std::mem::size_of::<f32>();
        let stride = self.num_kv_heads * self.head_dim;
        let sink_bytes = (self.sink_k.capacity() + self.sink_v.capacity()) * elem;
        let win_bytes = (self.window_k.capacity() + self.window_v.capacity()) * elem;
        // Each landmark holds `key`, `value`, and `routing_key` (3 * stride f32).
        let lm_bytes = self.landmarks.capacity() * 3 * stride * elem;
        sink_bytes + win_bytes + lm_bytes
    }

    /// Advance the logical stream cursor without allocating additional slots (useful for testing
    /// multi-million-token logical positions such as `10_000_000` in milliseconds).
    pub fn advance_logical_position_for_test(&mut self, delta: usize) {
        self.total_tokens_seen = self.total_tokens_seen.saturating_add(delta);
        self.total_evicted_tokens = self.total_evicted_tokens.saturating_add(delta);
        for i in 0..self.window_len {
            let slot = (self.window_head + i) % self.config.window_size;
            self.window_positions[slot] = self.window_positions[slot].saturating_add(delta);
        }
    }

    /// Reset all cached tokens and landmarks while preserving pre-allocated `O(1)` buffers.
    pub fn reset(&mut self) {
        self.sink_len = 0;
        self.window_head = 0;
        self.window_len = 0;
        self.landmarks.clear();
        self.total_tokens_seen = 0;
        self.total_evicted_tokens = 0;
        self.total_landmarks_created = 0;
        self.total_landmarks_evicted = 0;
        self.query_steps = 0;
    }

    /// Return a copy of pinned sink token `idx` `(k, v)` (`[num_kv_heads * head_dim]`).
    pub fn sink_token_kv(&self, idx: usize) -> Option<(&[f32], &[f32])> {
        if idx >= self.sink_len {
            return None;
        }
        let stride = self.num_kv_heads * self.head_dim;
        let off = idx * stride;
        Some((
            &self.sink_k[off..off + stride],
            &self.sink_v[off..off + stride],
        ))
    }

    /// Append a single token's flat `[num_kv_heads * head_dim]` `(k, v)` slices in `O(1)` amortized
    /// time and strictly `O(1)` memory.
    #[inline]
    pub fn append_token_slices(&mut self, k_tok: &[f32], v_tok: &[f32]) -> Result<()> {
        let stride = self.num_kv_heads * self.head_dim;
        if k_tok.len() != stride || v_tok.len() != stride {
            hanzo_ml::bail!(
                "UnlimitedQsaCache::append_token_slices: expected len {stride}, got k={} v={}",
                k_tok.len(),
                v_tok.len()
            );
        }
        let logical_pos = self.total_tokens_seen;
        self.total_tokens_seen += 1;

        if self.sink_len < self.config.sink_tokens {
            let off = self.sink_len * stride;
            self.sink_k[off..off + stride].copy_from_slice(k_tok);
            self.sink_v[off..off + stride].copy_from_slice(v_tok);
            self.sink_positions[self.sink_len] = logical_pos;
            self.sink_len += 1;
            return Ok(());
        }

        if self.window_len == self.config.window_size {
            let evict_count = self.config.block_size.min(self.window_len).max(1);
            self.evict_oldest_window_block(evict_count);
        }

        let write_slot = (self.window_head + self.window_len) % self.config.window_size;
        let off = write_slot * stride;
        self.window_k[off..off + stride].copy_from_slice(k_tok);
        self.window_v[off..off + stride].copy_from_slice(v_tok);
        self.window_positions[write_slot] = logical_pos;
        self.window_len += 1;
        Ok(())
    }

    /// Append a batch/chunk of tokens from tensors `k, v` of shape `[1, num_kv_heads, seq_len, head_dim]`.
    pub fn append(&mut self, k: &Tensor, v: &Tensor) -> Result<()> {
        let (b_k, h_k, seq_len, d_k) = k.dims4()?;
        let (b_v, h_v, seq_v, d_v) = v.dims4()?;
        if b_k != 1 || b_v != 1 {
            hanzo_ml::bail!("UnlimitedQsaCache::append supports batch=1, got b_k={b_k} b_v={b_v}");
        }
        if h_k != self.num_kv_heads
            || h_v != self.num_kv_heads
            || d_k != self.head_dim
            || d_v != self.head_dim
            || seq_len != seq_v
        {
            hanzo_ml::bail!(
                "UnlimitedQsaCache::append shape mismatch: expected [1, {}, T, {}], got k={:?} v={:?}",
                self.num_kv_heads,
                self.head_dim,
                k.dims(),
                v.dims()
            );
        }
        if seq_len == 0 {
            return Ok(());
        }

        let k_vec: Vec<f32> = k
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?
            .contiguous()?
            .flatten_all()?
            .to_vec1()?;
        let v_vec: Vec<f32> = v
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?
            .contiguous()?
            .flatten_all()?
            .to_vec1()?;

        let stride = self.num_kv_heads * self.head_dim;
        let mut tok_k = vec![0.0f32; stride];
        let mut tok_v = vec![0.0f32; stride];
        for t in 0..seq_len {
            for h in 0..self.num_kv_heads {
                let src = (h * seq_len + t) * self.head_dim;
                let dst = h * self.head_dim;
                tok_k[dst..dst + self.head_dim].copy_from_slice(&k_vec[src..src + self.head_dim]);
                tok_v[dst..dst + self.head_dim].copy_from_slice(&v_vec[src..src + self.head_dim]);
            }
            self.append_token_slices(&tok_k, &tok_v)?;
        }
        Ok(())
    }

    /// Evict the oldest `evict_count` tokens from the circular hot window as one contiguous
    /// [`EvictedKvBlock`], deliver it to any registered [`EvictionAbsorber`], and compress it into
    /// the bounded landmark pool.
    fn evict_oldest_window_block(&mut self, evict_count: usize) {
        let count = evict_count.min(self.window_len);
        if count == 0 {
            return;
        }
        let stride = self.num_kv_heads * self.head_dim;
        let mut keys = Vec::with_capacity(count * stride);
        let mut values = Vec::with_capacity(count * stride);
        let start_pos = self.window_positions[self.window_head];
        let mut last_pos = start_pos;

        for i in 0..count {
            let slot = (self.window_head + i) % self.config.window_size;
            let off = slot * stride;
            keys.extend_from_slice(&self.window_k[off..off + stride]);
            values.extend_from_slice(&self.window_v[off..off + stride]);
            last_pos = self.window_positions[slot];
        }

        self.window_head = (self.window_head + count) % self.config.window_size;
        self.window_len -= count;
        self.total_evicted_tokens += count;

        let block = EvictedKvBlock {
            layer_idx: self.layer_idx,
            start_pos,
            end_pos: last_pos + 1,
            token_count: count,
            num_kv_heads: self.num_kv_heads,
            head_dim: self.head_dim,
            keys,
            values,
        };

        // 1. Zen 8 / Satori online eviction absorber hook (receives EVERY evicted block intact).
        if let Some(absorber) = self.absorber.as_mut() {
            absorber.absorb_evicted_block(&block);
        }
        if let Some(ttt) = self.ttt_absorber.as_mut() {
            ttt.absorb_evicted_block(&block);
        }

        // 2. Compress into bounded landmark tier (`<= config.landmark_budget`).
        if self.config.landmark_budget > 0 {
            let landmark = compress_evicted_block_to_landmark(&block);
            self.insert_landmark(landmark);
        }
    }

    fn insert_landmark(&mut self, landmark: EvictedLandmark) {
        self.total_landmarks_created += 1;
        if self.landmarks.len() >= self.config.landmark_budget {
            let victim_idx = match self.config.landmark_eviction_policy {
                LandmarkEvictionPolicy::Fifo => 0,
                LandmarkEvictionPolicy::ImportanceWeighted => {
                    let mut best_victim = 0usize;
                    let mut lowest_score = f32::INFINITY;
                    let mut oldest_pos = usize::MAX;
                    for (idx, lm) in self.landmarks.iter().enumerate() {
                        let s = lm.retention_score();
                        if s < lowest_score - 1e-6
                            || ((s - lowest_score).abs() <= 1e-6 && lm.start_pos < oldest_pos)
                        {
                            lowest_score = s;
                            oldest_pos = lm.start_pos;
                            best_victim = idx;
                        }
                    }
                    best_victim
                }
            };
            self.landmarks.remove(victim_idx);
            self.total_landmarks_evicted += 1;
        }
        self.landmarks.push(landmark);
    }

    /// Select up to `config.top_k_landmarks` evicted landmarks matching `q` (`[1, Hq, Tq, D]`)
    /// via QSA centroid dot-product routing, returned in ascending chronological order.
    pub fn select_top_k_landmarks(&mut self, q: &Tensor) -> Result<Vec<usize>> {
        if self.landmarks.is_empty() || self.config.top_k_landmarks == 0 {
            return Ok(Vec::new());
        }
        let (b, h_q, q_len, d) = q.dims4()?;
        if b != 1 || d != self.head_dim || h_q == 0 || !h_q.is_multiple_of(self.num_kv_heads) {
            hanzo_ml::bail!(
                "UnlimitedQsaCache::select_top_k_landmarks: invalid q shape {:?} for h_kv={}, d={}",
                q.dims(),
                self.num_kv_heads,
                self.head_dim
            );
        }
        let n_kv_groups = h_q / self.num_kv_heads;
        let q_vec: Vec<f32> = q
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?
            .contiguous()?
            .flatten_all()?
            .to_vec1()?;

        let num_lm = self.landmarks.len();
        let mut scores = vec![f32::NEG_INFINITY; num_lm];
        let inv_sqrt_d = 1.0 / (d as f32).sqrt();

        // For each landmark, take max over query tokens in the chunk and sum over KV heads of the
        // best-matching query head inside each GQA group (so any head seeking a needle wins!).
        for (lm_idx, lm) in self.landmarks.iter().enumerate() {
            let mut best_q_score = f32::NEG_INFINITY;
            for qi in 0..q_len {
                let mut total = 0.0f32;
                for kv_h in 0..self.num_kv_heads {
                    let r_key = &lm.routing_key[kv_h * d..(kv_h + 1) * d];
                    let mut group_max = f32::NEG_INFINITY;
                    for g in 0..n_kv_groups {
                        let qh = kv_h * n_kv_groups + g;
                        let q_off = (qh * q_len + qi) * d;
                        let q_slice = &q_vec[q_off..q_off + d];
                        let s = dot_f32(q_slice, r_key) * inv_sqrt_d;
                        if s > group_max {
                            group_max = s;
                        }
                    }
                    total += group_max;
                }
                if total > best_q_score {
                    best_q_score = total;
                }
            }
            scores[lm_idx] = best_q_score;
        }

        let k = self.config.top_k_landmarks.min(num_lm);
        let mut order: Vec<usize> = (0..num_lm).collect();
        order.sort_by(|&a, &b| {
            scores[b].total_cmp(&scores[a]).then_with(|| {
                self.landmarks[a]
                    .start_pos
                    .cmp(&self.landmarks[b].start_pos)
            })
        });
        order.truncate(k);
        // Keep chronological order for causal masking & relative RoPE re-indexing.
        order.sort_by_key(|&idx| self.landmarks[idx].start_pos);

        self.query_steps += 1;
        let step = self.query_steps;
        for &idx in &order {
            self.landmarks[idx].retrieval_hits += 1;
            self.landmarks[idx].last_hit_step = step;
        }
        Ok(order)
    }

    /// Assemble the bounded active KV view:
    /// `[Sinks] ∪ [Top-K Evicted Landmarks] ∪ [Hot Sliding Window]`.
    ///
    /// When `config.rope_reindex == true`, applies StreamingLLM-style relative cache-slot RoPE
    /// positions `0..active_len` (strictly `< sink_tokens + top_k_landmarks + window_size`) to
    /// every gathered key slot so frozen Zen 7 weights never see out-of-distribution positions.
    pub fn gather_active_kv(&mut self, q: &Tensor, device: &Device) -> Result<ActiveKvView> {
        let selected_landmark_indices = self.select_top_k_landmarks(q)?;
        let sink_count = self.sink_len;
        let landmark_count = selected_landmark_indices.len();
        let window_count = self.window_len;
        let active_len = sink_count + landmark_count + window_count;

        let h_kv = self.num_kv_heads;
        let d = self.head_dim;
        let stride = h_kv * d;

        let mut k_htd = vec![0.0f32; h_kv * active_len * d];
        let mut v_htd = vec![0.0f32; h_kv * active_len * d];
        let mut logical_positions = Vec::with_capacity(active_len);

        let mut write_slot_kv = |slot_idx: usize, k_src: &[f32], v_src: &[f32], rope_pos: usize| {
            for h in 0..h_kv {
                let s_off = h * d;
                let d_off = (h * active_len + slot_idx) * d;
                k_htd[d_off..d_off + d].copy_from_slice(&k_src[s_off..s_off + d]);
                v_htd[d_off..d_off + d].copy_from_slice(&v_src[s_off..s_off + d]);
                if self.config.rope_reindex {
                    apply_rope_in_place(
                        &mut k_htd[d_off..d_off + d],
                        rope_pos,
                        self.config.rotary_dim,
                        self.config.rope_theta,
                        false,
                    );
                }
            }
        };

        let mut slot = 0usize;
        // 1. Pinned Attention Sinks
        for i in 0..sink_count {
            let off = i * stride;
            let lpos = self.sink_positions[i];
            logical_positions.push(lpos);
            write_slot_kv(
                slot,
                &self.sink_k[off..off + stride],
                &self.sink_v[off..off + stride],
                slot,
            );
            slot += 1;
        }

        // 2. Selected Top-K Evicted Landmarks (in ascending chronological order)
        for &lm_idx in &selected_landmark_indices {
            let lm = &self.landmarks[lm_idx];
            logical_positions.push(lm.end_pos.saturating_sub(1));
            write_slot_kv(slot, &lm.key, &lm.value, slot);
            slot += 1;
        }

        // 3. Hot Sliding Window (unwrapped in chronological order)
        for i in 0..window_count {
            let ring_slot = (self.window_head + i) % self.config.window_size;
            let off = ring_slot * stride;
            let lpos = self.window_positions[ring_slot];
            logical_positions.push(lpos);
            write_slot_kv(
                slot,
                &self.window_k[off..off + stride],
                &self.window_v[off..off + stride],
                slot,
            );
            slot += 1;
        }

        let rope_positions = if self.config.rope_reindex {
            (0..active_len).collect()
        } else {
            logical_positions.clone()
        };

        let shape = (1, h_kv, active_len, d);
        let k = Tensor::from_vec(k_htd, shape, device)?;
        let v = Tensor::from_vec(v_htd, shape, device)?;

        Ok(ActiveKvView {
            k,
            v,
            rope_positions,
            logical_positions,
            selected_landmark_indices,
            sink_count,
            landmark_count,
            window_count,
        })
    }

    /// Execute numerically stable causal scaled dot-product attention over the bounded active view
    /// `[Sinks] ∪ [Top-K Evicted Landmarks] ∪ [Hot Sliding Window]`.
    ///
    /// Expects `q` of shape `[1, num_q_heads, q_len, head_dim]` where `num_q_heads % num_kv_heads == 0`.
    /// Queries correspond to the trailing `q_len` tokens of the current cache (`q_slot = active_len - q_len + qi`).
    pub fn attend_unlimited_qsa(
        &mut self,
        q: &Tensor,
        softmax_scale: f32,
    ) -> Result<UnlimitedQsaAttentionOutput> {
        let (b, h_q, q_len, d) = q.dims4()?;
        if b != 1 || d != self.head_dim || h_q == 0 || !h_q.is_multiple_of(self.num_kv_heads) {
            hanzo_ml::bail!(
                "UnlimitedQsaCache::attend_unlimited_qsa: invalid q shape {:?} for h_kv={}, d={}",
                q.dims(),
                self.num_kv_heads,
                self.head_dim
            );
        }
        let orig_dtype = q.dtype();
        let device = q.device();
        let active_view = self.gather_active_kv(q, device)?;
        let active_len = active_view.active_len();
        if active_len == 0 || q_len == 0 {
            let output = Tensor::zeros((1, h_q, q_len, d), orig_dtype, device)?;
            return Ok(UnlimitedQsaAttentionOutput {
                output,
                active_view,
                q_rope_positions: Vec::new(),
                sink_attn_mass: 0.0,
                landmark_attn_mass: 0.0,
                window_attn_mass: 0.0,
            });
        }

        let mut q_vec: Vec<f32> = q
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?
            .contiguous()?
            .flatten_all()?
            .to_vec1()?;
        let k_vec: Vec<f32> = active_view
            .k
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?
            .contiguous()?
            .flatten_all()?
            .to_vec1()?;
        let v_vec: Vec<f32> = active_view
            .v
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?
            .contiguous()?
            .flatten_all()?
            .to_vec1()?;

        let q_slot_base = active_len.saturating_sub(q_len);
        let mut q_rope_positions = Vec::with_capacity(q_len);
        for qi in 0..q_len {
            let q_slot = (q_slot_base + qi).min(active_len - 1);
            let rpos = if self.config.rope_reindex {
                q_slot
            } else {
                active_view.logical_positions[q_slot]
            };
            q_rope_positions.push(rpos);
            if self.config.rope_reindex {
                for qh in 0..h_q {
                    let q_off = (qh * q_len + qi) * d;
                    apply_rope_in_place(
                        &mut q_vec[q_off..q_off + d],
                        rpos,
                        self.config.rotary_dim,
                        self.config.rope_theta,
                        false,
                    );
                }
            }
        }

        let n_kv_groups = h_q / self.num_kv_heads;
        let sink_end = active_view.sink_count;
        let landmark_end = sink_end + active_view.landmark_count;

        let mut out_vec = vec![0.0f32; h_q * q_len * d];
        let mut logits = vec![0.0f32; active_len];
        let mut probs = vec![0.0f32; active_len];

        let mut sink_mass_sum = 0.0f64;
        let mut landmark_mass_sum = 0.0f64;
        let mut window_mass_sum = 0.0f64;
        let total_rows = (h_q * q_len) as f64;

        for qh in 0..h_q {
            let kv_h = qh / n_kv_groups;
            let k_head_base = kv_h * active_len * d;
            let v_head_base = kv_h * active_len * d;
            for qi in 0..q_len {
                let q_slot = (q_slot_base + qi).min(active_len - 1);
                let visible_len = q_slot + 1;
                let q_off = (qh * q_len + qi) * d;
                let q_slice = &q_vec[q_off..q_off + d];

                let mut max_logit = f32::NEG_INFINITY;
                for kj in 0..visible_len {
                    let k_off = k_head_base + kj * d;
                    let s = dot_f32(q_slice, &k_vec[k_off..k_off + d]) * softmax_scale;
                    logits[kj] = s;
                    if s > max_logit {
                        max_logit = s;
                    }
                }

                let mut denom = 0.0f32;
                for kj in 0..visible_len {
                    let p = (logits[kj] - max_logit).exp();
                    probs[kj] = p;
                    denom += p;
                }
                let inv_denom = if denom > NORM_EPS {
                    1.0 / denom
                } else {
                    1.0 / (visible_len as f32)
                };

                let out_off = (qh * q_len + qi) * d;
                let out_slice = &mut out_vec[out_off..out_off + d];
                for kj in 0..visible_len {
                    let w = probs[kj] * inv_denom;
                    if kj < sink_end {
                        sink_mass_sum += f64::from(w);
                    } else if kj < landmark_end {
                        landmark_mass_sum += f64::from(w);
                    } else {
                        window_mass_sum += f64::from(w);
                    }
                    let v_off = v_head_base + kj * d;
                    let v_slice = &v_vec[v_off..v_off + d];
                    for j in 0..d {
                        out_slice[j] += w * v_slice[j];
                    }
                }
            }
        }

        let output = Tensor::from_vec(out_vec, (1, h_q, q_len, d), device)?.to_dtype(orig_dtype)?;

        Ok(UnlimitedQsaAttentionOutput {
            output,
            active_view,
            q_rope_positions,
            sink_attn_mass: (sink_mass_sum / total_rows) as f32,
            landmark_attn_mass: (landmark_mass_sum / total_rows) as f32,
            window_attn_mass: (window_mass_sum / total_rows) as f32,
        })
    }

    /// Execute Unlimited QSA-SW attention and fuse with the attached native
    /// [`TttEvictionAbsorber`] using calibrated Kai confidence fusion
    /// ([`crate::kv_cache::ttt_absorber::fuse_qsa_and_ttt_detailed`]).
    ///
    /// When no [`TttEvictionAbsorber`] is attached or zero tokens have been evicted so far,
    /// returns the pure QSA-SW output bit-identically with `kai_ttt_weight == 0.0`.
    pub fn attend_unlimited_qsa_with_ttt(
        &mut self,
        q: &Tensor,
        softmax_scale: f32,
    ) -> Result<TttFusedAttentionOutput> {
        let qsa = self.attend_unlimited_qsa(q, softmax_scale)?;
        let Some(ttt) = self.ttt_absorber.as_ref() else {
            return Ok(TttFusedAttentionOutput {
                output: qsa.output.clone(),
                qsa_output: qsa.output.clone(),
                ttt_output: qsa.output,
                active_view: qsa.active_view,
                landmark_max_sim: 1.0,
                ttt_surprise: f32::INFINITY,
                kai_ttt_weight: 0.0,
            });
        };

        let (_, h_q, q_len, d) = q.dims4()?;
        let orig_dtype = q.dtype();
        let device = q.device();

        // Zero-regression guard: before any eviction has occurred, all tokens remain resident in
        // sinks + hot sliding window, so fail closed to bit-exact QSA output.
        if ttt.runtime_state().tokens_absorbed == 0 || q_len == 0 {
            return Ok(TttFusedAttentionOutput {
                output: qsa.output.clone(),
                qsa_output: qsa.output.clone(),
                ttt_output: qsa.output,
                active_view: qsa.active_view,
                landmark_max_sim: 1.0,
                ttt_surprise: f32::INFINITY,
                kai_ttt_weight: 0.0,
            });
        }

        let q_vec: Vec<f32> = q
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?
            .contiguous()?
            .flatten_all()?
            .to_vec1()?;
        let qsa_vec: Vec<f32> = qsa
            .output
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?
            .contiguous()?
            .flatten_all()?
            .to_vec1()?;

        let n_kv_groups = h_q / self.num_kv_heads;
        let stride = self.num_kv_heads * d;
        let ttt_surprise = ttt.runtime_state().surprise_ema as f32;
        let ttt_heads = ttt.config().num_heads;

        let mut ttt_vec = vec![0.0f32; h_q * q_len * d];
        let mut fused_vec = vec![0.0f32; h_q * q_len * d];
        let mut max_sim_sum = 0.0f64;
        let mut weight_sum = 0.0f64;
        let total_rows = (h_q * q_len) as f64;

        for qh in 0..h_q {
            let kv_h = qh / n_kv_groups;
            let ttt_h = kv_h.min(ttt_heads - 1);
            for qi in 0..q_len {
                let off = (qh * q_len + qi) * d;
                let q_slice = &q_vec[off..off + d];
                let q_norm = l2_norm_f32(q_slice);

                // Compute max cosine similarity against retrieved landmarks AND active hot window.
                let mut best_cos = -1.0f32;
                if q_norm > NORM_EPS {
                    let inv_q = 1.0 / q_norm;
                    for &lm_idx in &qsa.active_view.selected_landmark_indices {
                        let r_key = &self.landmarks[lm_idx].routing_key[kv_h * d..(kv_h + 1) * d];
                        let cos = dot_f32(q_slice, r_key) * inv_q;
                        if cos > best_cos {
                            best_cos = cos;
                        }
                    }
                    for i in 0..self.window_len {
                        let slot = (self.window_head + i) % self.config.window_size;
                        let k_off = slot * stride + kv_h * d;
                        let k_slice = &self.window_k[k_off..k_off + d];
                        let kn = l2_norm_f32(k_slice);
                        if kn > NORM_EPS {
                            let cos = dot_f32(q_slice, k_slice) * inv_q / kn;
                            if cos > best_cos {
                                best_cos = cos;
                            }
                        }
                    }
                }
                if best_cos < -0.9999 {
                    best_cos = 0.0;
                }

                ttt.query_fast_weights_head_into(ttt_h, q_slice, &mut ttt_vec[off..off + d]);
                let fused = fuse_qsa_and_ttt_detailed(
                    &qsa_vec[off..off + d],
                    &ttt_vec[off..off + d],
                    best_cos,
                    ttt_surprise,
                    KaiFusionConfig::default(),
                );
                fused_vec[off..off + d].copy_from_slice(&fused.fused);
                max_sim_sum += f64::from(best_cos);
                weight_sum += f64::from(fused.ttt_weight);
            }
        }

        let output =
            Tensor::from_vec(fused_vec, (1, h_q, q_len, d), device)?.to_dtype(orig_dtype)?;
        let ttt_output =
            Tensor::from_vec(ttt_vec, (1, h_q, q_len, d), device)?.to_dtype(orig_dtype)?;

        Ok(TttFusedAttentionOutput {
            output,
            qsa_output: qsa.output,
            ttt_output,
            active_view: qsa.active_view,
            landmark_max_sim: (max_sim_sum / total_rows) as f32,
            ttt_surprise,
            kai_ttt_weight: (weight_sum / total_rows) as f32,
        })
    }
}

/// Tensor-level Unlimited QSA-SW SDPA adapter used by [`crate::attention::Sdpa::run_attention`]
/// when [`UnlimitedQsaConfig`] is enabled (including when composed with `sliding_window: Some(W)`).
///
/// Accepts post-RoPE `q` (`[1, Hq, Tq, D]`), `k`/`v` (`[1, Hkv, Tk, D]`). When `cfg.rope_reindex`
/// is enabled, un-rotates incoming logical positions `0..Tk` and `Tk-Tq..Tk` before streaming into
/// [`UnlimitedQsaCache`] so the bounded active view is cleanly re-indexed into `[0, S + K + W)`.
pub fn unlimited_qsa_sdpa(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    sdpa_params: &SdpaParams,
    cfg: &UnlimitedQsaConfig,
) -> Result<Tensor> {
    let (b_q, h_q, q_len, d) = q.dims4()?;
    let (b_k, h_kv, kv_len, d_k) = k.dims4()?;
    if b_q != 1 || b_k != 1 || d != d_k || !h_q.is_multiple_of(h_kv) {
        hanzo_ml::bail!(
            "unlimited_qsa_sdpa: incompatible shapes q={:?} k={:?}",
            q.dims(),
            k.dims()
        );
    }

    let mut cache = UnlimitedQsaCache::new(cfg.clone(), h_kv, d)?;
    let orig_dtype = q.dtype();
    let device = q.device();

    if cfg.rope_reindex {
        // Un-rotate logical positions before ingest so `gather_active_kv` applies exact relative
        // cache-slot positions `[0..active_len)` without double rotation.
        let mut k_vec: Vec<f32> = k
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?
            .contiguous()?
            .flatten_all()?
            .to_vec1()?;
        for h in 0..h_kv {
            for pos in 0..kv_len {
                let off = (h * kv_len + pos) * d;
                unrotate_rope_in_place(
                    &mut k_vec[off..off + d],
                    pos,
                    cfg.rotary_dim,
                    cfg.rope_theta,
                );
            }
        }
        let k_unrot = Tensor::from_vec(k_vec, (1, h_kv, kv_len, d), &Device::Cpu)?;
        let v_cpu = v.to_device(&Device::Cpu)?.to_dtype(DType::F32)?;
        cache.append(&k_unrot, &v_cpu)?;

        let mut q_vec: Vec<f32> = q
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?
            .contiguous()?
            .flatten_all()?
            .to_vec1()?;
        let q_logical_start = kv_len.saturating_sub(q_len);
        for h in 0..h_q {
            for qi in 0..q_len {
                let off = (h * q_len + qi) * d;
                unrotate_rope_in_place(
                    &mut q_vec[off..off + d],
                    q_logical_start + qi,
                    cfg.rotary_dim,
                    cfg.rope_theta,
                );
            }
        }
        let q_unrot = Tensor::from_vec(q_vec, (1, h_q, q_len, d), &Device::Cpu)?;
        let out = cache.attend_unlimited_qsa(&q_unrot, sdpa_params.softmax_scale)?;
        out.output.to_device(device)?.to_dtype(orig_dtype)
    } else {
        cache.append(k, v)?;
        let out = cache.attend_unlimited_qsa(q, sdpa_params.softmax_scale)?;
        out.output.to_device(device)?.to_dtype(orig_dtype)
    }
}

/// Constant `O(1)` vs Linear `O(N)` KV memory budget comparison for Zen 7 (or any hybrid model).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct UnlimitedQsaMemoryEstimate {
    /// Number of full-attention (QSA) layers.
    pub attention_layers: usize,
    /// Number of KV heads per attention layer.
    pub kv_heads: usize,
    /// Head dimension per KV head.
    pub head_dim: usize,
    /// Logical context length evaluated (`total_tokens`).
    pub total_tokens: usize,
    /// Linear `O(N)` full-KV bytes across all `attention_layers` at `total_tokens`.
    pub linear_kv_bytes: usize,
    /// Constant `O(1)` Unlimited QSA-SW KV bytes (sinks + hot window + landmarks) across all
    /// `attention_layers` (independent of `total_tokens` once past window capacity).
    pub unlimited_qsa_kv_bytes: usize,
    /// Constant `O(1)` landmark routing-centroid bytes (F32) across all `attention_layers`.
    pub landmark_routing_bytes: usize,
    /// Constant `O(1)` GDN recurrent + Conv1D state bytes (Zen 7's 30 GDN layers, `0` if N/A).
    pub gdn_recurrent_bytes: usize,
    /// Exact constant `O(1)` stored KV slots per layer (`sink_tokens + window_size + landmark_budget`).
    pub constant_slots_per_layer: usize,
}

impl UnlimitedQsaMemoryEstimate {
    /// Total constant `O(1)` QSA-SW attention memory (KV + landmark routing centroids).
    #[inline]
    pub const fn total_unlimited_qsa_attention_bytes(&self) -> usize {
        self.unlimited_qsa_kv_bytes + self.landmark_routing_bytes
    }

    /// Total constant `O(1)` hybrid state memory (30 GDN layers + 10 QSA-SW layers).
    #[inline]
    pub const fn total_hybrid_constant_bytes(&self) -> usize {
        self.unlimited_qsa_kv_bytes + self.landmark_routing_bytes + self.gdn_recurrent_bytes
    }

    /// Memory savings ratio (`1.0 - unlimited / linear`) on attention KV layers.
    #[inline]
    pub fn kv_savings_ratio(&self) -> f64 {
        if self.linear_kv_bytes == 0 {
            return 0.0;
        }
        1.0 - (self.total_unlimited_qsa_attention_bytes() as f64 / self.linear_kv_bytes as f64)
    }

    /// Compression multiplier (`linear / unlimited`) on attention KV layers.
    #[inline]
    pub fn kv_compression_factor(&self) -> f64 {
        let denom = self.total_unlimited_qsa_attention_bytes();
        if denom == 0 {
            return 0.0;
        }
        self.linear_kv_bytes as f64 / denom as f64
    }
}

/// Estimate exact linear `O(N)` KV memory vs constant `O(1)` Unlimited QSA-SW memory for
/// `layers` full-attention layers (`kv_heads`, `head_dim`) at `total_tokens`.
///
/// For canonical Zen 7 35B-A3B (`layers = 10`, `kv_heads = 2`, `head_dim = 256`, `kv_dtype = BF16`,
/// `W = 8192`, `S = 16`, `L = 1024`), also populates `gdn_recurrent_bytes` when `layers == 10`
/// using [`Zen7ArchDims::default()`] (`~61.9 MiB` across 30 GDN layers).
pub fn estimate_zen7_kv_bytes(
    layers: usize,
    kv_heads: usize,
    head_dim: usize,
    total_tokens: usize,
    kv_dtype: DType,
    cfg: &UnlimitedQsaConfig,
) -> UnlimitedQsaMemoryEstimate {
    let elem_bytes = kv_dtype.size_in_bytes();
    let bytes_per_slot_all_layers = layers
        .saturating_mul(2) // K + V
        .saturating_mul(kv_heads)
        .saturating_mul(head_dim)
        .saturating_mul(elem_bytes);

    let constant_slots_per_layer = cfg.max_stored_slots();
    let linear_kv_bytes = total_tokens.saturating_mul(bytes_per_slot_all_layers);
    let unlimited_qsa_kv_bytes = constant_slots_per_layer.saturating_mul(bytes_per_slot_all_layers);
    // Routing centroids kept in F32 for high-precision cosine/dot Top-K selection.
    let landmark_routing_bytes = layers
        .saturating_mul(cfg.landmark_budget)
        .saturating_mul(kv_heads)
        .saturating_mul(head_dim)
        .saturating_mul(std::mem::size_of::<f32>());

    let gdn_recurrent_bytes = if layers == Zen7ArchDims::default().kv_layers {
        Zen7ArchDims::default().gdn_state_bytes_per_user()
    } else {
        0
    };

    UnlimitedQsaMemoryEstimate {
        attention_layers: layers,
        kv_heads,
        head_dim,
        total_tokens,
        linear_kv_bytes,
        unlimited_qsa_kv_bytes,
        landmark_routing_bytes,
        gdn_recurrent_bytes,
        constant_slots_per_layer,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
        let denom = l2_norm_f32(a) * l2_norm_f32(b);
        if denom <= NORM_EPS {
            return 0.0;
        }
        dot_f32(a, b) / denom
    }

    /// Deterministic unit-ish background haystack token with subtle variation around a background cone.
    fn haystack_kv(pos: usize, num_kv_heads: usize, head_dim: usize) -> (Vec<f32>, Vec<f32>) {
        let stride = num_kv_heads * head_dim;
        let mut k = vec![0.0f32; stride];
        let mut v = vec![0.0f32; stride];
        for h in 0..num_kv_heads {
            for j in 0..head_dim {
                // Background haystack occupies low-index dimensions with small perturbations.
                let idx = h * head_dim + j;
                let phase = (pos as f32) * 0.037 + (j as f32) * 0.13 + (h as f32) * 0.7;
                k[idx] = if j < head_dim / 2 {
                    0.25 + 0.08 * phase.sin()
                } else {
                    0.02 * phase.cos()
                };
                v[idx] = if j < head_dim / 2 {
                    0.15 * phase.cos()
                } else {
                    0.01 * phase.sin()
                };
            }
        }
        (k, v)
    }

    /// Distinctive needle token orthogonal to the haystack background cone.
    fn needle_kv(num_kv_heads: usize, head_dim: usize) -> (Vec<f32>, Vec<f32>) {
        let stride = num_kv_heads * head_dim;
        let mut k = vec![0.0f32; stride];
        let mut v = vec![0.0f32; stride];
        for h in 0..num_kv_heads {
            for j in (head_dim / 2)..head_dim {
                let idx = h * head_dim + j;
                let sign = if (j + h) % 2 == 0 { 1.0 } else { -1.0 };
                k[idx] = sign * 1.4;
                v[idx] = sign * 2.5;
            }
        }
        (k, v)
    }

    struct RecordingAbsorber {
        blocks: Arc<Mutex<Vec<EvictedKvBlock>>>,
    }

    impl EvictionAbsorber for RecordingAbsorber {
        fn absorb_evicted_block(&mut self, block: &EvictedKvBlock) {
            self.blocks.lock().unwrap().push(block.clone());
        }
    }

    #[test]
    fn test_config_validation_and_bounds() {
        let cfg = UnlimitedQsaConfig::zen7_default();
        assert!(cfg.validate().is_ok());
        assert_eq!(cfg.sink_tokens, 16);
        assert_eq!(cfg.window_size, 8_192);
        assert_eq!(cfg.landmark_budget, 1_024);
        assert_eq!(cfg.block_size, 64);
        assert_eq!(cfg.top_k_landmarks, 64);
        assert!(cfg.rope_reindex);
        assert_eq!(cfg.max_stored_slots(), 16 + 8_192 + 1_024);
        assert_eq!(cfg.max_active_slots(), 16 + 64 + 8_192);

        assert!(cfg.clone().with_window_size(0).validate().is_err());
        assert!(cfg.clone().with_block_size(0).validate().is_err());
        assert!(cfg.clone().with_block_size(9_000).validate().is_err());
        assert!(cfg.clone().with_rope_theta(0.5).validate().is_err());
        assert!(cfg.clone().with_rope_theta(f32::NAN).validate().is_err());
        assert!(cfg.clone().with_rotary_dim(63).validate().is_err());
    }

    #[test]
    fn test_o1_constant_memory_across_100k_streamed_tokens() -> Result<()> {
        let cfg = UnlimitedQsaConfig::default()
            .with_sink_tokens(8)
            .with_window_size(256)
            .with_landmark_budget(128)
            .with_block_size(16)
            .with_top_k_landmarks(16);
        let expected_slots = cfg.sink_tokens + cfg.window_size + cfg.landmark_budget;
        assert_eq!(expected_slots, 392);

        let mut cache = UnlimitedQsaCache::new(cfg.clone(), 2, 32)?;
        let initial_bytes = cache.allocated_kv_bytes();
        let stride = 2 * 32;
        let mut tok_k = vec![0.0f32; stride];
        let mut tok_v = vec![0.0f32; stride];

        for pos in 0..100_000usize {
            let v = (pos as f32) * 0.001;
            tok_k[0] = v.sin();
            tok_k[1] = v.cos();
            tok_v[0] = v.cos();
            tok_v[1] = v.sin();
            cache.append_token_slices(&tok_k, &tok_v)?;

            if matches!(pos + 1, 1_000 | 10_000 | 50_000 | 100_000) {
                assert_eq!(
                    cache.allocated_slots(),
                    expected_slots,
                    "allocated_slots must stay strictly constant O(1) at pos={}",
                    pos + 1
                );
                assert_eq!(
                    cache.allocated_kv_bytes(),
                    initial_bytes,
                    "allocated_kv_bytes must stay strictly constant O(1) at pos={}",
                    pos + 1
                );
                assert!(cache.stored_slots() <= expected_slots);
                assert_eq!(
                    cache.sink_len() + cache.total_evicted_tokens() + cache.window_len(),
                    cache.total_tokens_seen()
                );
            }
        }

        assert_eq!(cache.total_tokens_seen(), 100_000);
        assert_eq!(cache.sink_len(), 8);
        assert_eq!(cache.landmark_len(), 128);
        assert!(cache.window_len() <= 256);
        assert_eq!(cache.allocated_slots(), expected_slots);
        assert_eq!(cache.allocated_kv_bytes(), initial_bytes);
        println!(
            "[O(1) 100K stream] total_tokens_seen={} allocated_slots={} stored_slots={} allocated_kv_bytes={}",
            cache.total_tokens_seen(),
            cache.allocated_slots(),
            cache.stored_slots(),
            cache.allocated_kv_bytes()
        );
        Ok(())
    }

    #[test]
    fn test_niah_beyond_window_10x_and_30x_recall() -> Result<()> {
        let num_kv_heads = 2;
        let head_dim = 64;
        let rotary_dim = 16; // Exact 1:4 partial rotary ratio matching Zen 7 (64 / 256)
        let window_size = 64;
        let sink_tokens = 4;
        let block_size = 16;
        let needle_pos = 20; // Placed right after sinks, well outside the final window!
        let (needle_k, needle_v) = needle_kv(num_kv_heads, head_dim);

        // Query matching the needle key
        let mut q_data = vec![0.0f32; num_kv_heads * head_dim];
        q_data.copy_from_slice(&needle_k);
        let q = Tensor::from_vec(q_data, (1, num_kv_heads, 1, head_dim), &Device::Cpu)?;
        let scale = 1.0 / (head_dim as f32).sqrt();

        for multiplier in [10usize, 30usize] {
            let total_tokens = window_size * multiplier;

            // (A) Naive sliding window (landmark_budget = 0, top_k_landmarks = 0)
            let naive_cfg = UnlimitedQsaConfig::default()
                .with_sink_tokens(sink_tokens)
                .with_window_size(window_size)
                .with_landmark_budget(0)
                .with_block_size(block_size)
                .with_top_k_landmarks(0)
                .with_rope_reindex(true)
                .with_rotary_dim(rotary_dim);
            let mut naive_cache = UnlimitedQsaCache::new(naive_cfg, num_kv_heads, head_dim)?;

            // (B) Unlimited QSA-SW with bounded Evicted-Landmark Top-K Tier
            let qsa_cfg = UnlimitedQsaConfig::default()
                .with_sink_tokens(sink_tokens)
                .with_window_size(window_size)
                .with_landmark_budget(256)
                .with_block_size(block_size)
                .with_top_k_landmarks(8)
                .with_rope_reindex(true)
                .with_rotary_dim(rotary_dim);
            let mut qsa_cache = UnlimitedQsaCache::new(qsa_cfg, num_kv_heads, head_dim)?;

            for pos in 0..total_tokens {
                let (k_tok, v_tok) = if pos == needle_pos {
                    (needle_k.clone(), needle_v.clone())
                } else {
                    haystack_kv(pos, num_kv_heads, head_dim)
                };
                naive_cache.append_token_slices(&k_tok, &v_tok)?;
                qsa_cache.append_token_slices(&k_tok, &v_tok)?;
            }

            let naive_res = naive_cache.attend_unlimited_qsa(&q, scale)?;
            let qsa_res = qsa_cache.attend_unlimited_qsa(&q, scale)?;

            let naive_out: Vec<f32> = naive_res.output.flatten_all()?.to_vec1()?;
            let qsa_out: Vec<f32> = qsa_res.output.flatten_all()?.to_vec1()?;

            let naive_cos = cosine_sim(&naive_out, &needle_v);
            let qsa_cos = cosine_sim(&qsa_out, &needle_v);
            println!(
                "[NIAH {multiplier}x window ({total_tokens} tok, W={window_size}, needle@{needle_pos})] naive_sw: landmark_mass={:.4} cos={:.4} | unlimited_qsa: landmark_mass={:.4} cos={:.4}",
                naive_res.landmark_attn_mass,
                naive_cos,
                qsa_res.landmark_attn_mass,
                qsa_cos
            );

            // Naive SW loses the evicted needle completely (~0% landmark mass, near-zero cosine).
            assert_eq!(
                naive_res.landmark_attn_mass, 0.0,
                "{multiplier}x window: naive SW has no landmark tier"
            );
            assert!(
                naive_cos < 0.15,
                "{multiplier}x window: naive SW should lose needle, got cos={naive_cos:.4}"
            );

            // Unlimited QSA-SW recovers the evicted needle via Top-K landmark routing!
            assert!(
                qsa_res.landmark_attn_mass > 0.90,
                "{multiplier}x window: expected >90% landmark attn mass, got {:.4}",
                qsa_res.landmark_attn_mass
            );
            assert!(
                qsa_cos > 0.95,
                "{multiplier}x window: expected >0.95 needle cosine match, got {qsa_cos:.4}"
            );
            // Confirm the exact landmark covering `needle_pos` was selected.
            let hit_needle_lm = qsa_res
                .active_view
                .selected_landmark_indices
                .iter()
                .any(|&idx| {
                    let lm = &qsa_cache.landmarks()[idx];
                    lm.start_pos <= needle_pos && needle_pos < lm.end_pos
                });
            assert!(
                hit_needle_lm,
                "{multiplier}x window: needle landmark must be in Top-K"
            );
        }
        Ok(())
    }

    #[test]
    fn test_rope_relative_reindexing_invariant_at_10m_logical_tokens() -> Result<()> {
        let cfg = UnlimitedQsaConfig::default()
            .with_sink_tokens(16)
            .with_window_size(128)
            .with_landmark_budget(64)
            .with_block_size(16)
            .with_top_k_landmarks(16)
            .with_rope_reindex(true)
            .with_rotary_dim(32);
        let max_bound = cfg.sink_tokens + cfg.top_k_landmarks + cfg.window_size;
        assert_eq!(max_bound, cfg.max_active_slots());
        assert_eq!(max_bound, 160);

        let mut cache = UnlimitedQsaCache::new(cfg.clone(), 2, 64)?;
        let (k_tok, v_tok) = haystack_kv(0, 2, 64);
        for pos in 0..512 {
            let (kt, vt) = haystack_kv(pos, 2, 64);
            cache.append_token_slices(&kt, &vt)?;
        }
        // Jump logical cursor past 10,000,000 tokens and stream another block.
        cache.advance_logical_position_for_test(10_000_000);
        for _ in 0..32 {
            cache.append_token_slices(&k_tok, &v_tok)?;
        }
        assert!(cache.total_tokens_seen() > 10_000_000);

        let q = Tensor::zeros((1, 4, 8, 64), DType::F32, &Device::Cpu)?;
        let res = cache.attend_unlimited_qsa(&q, 1.0 / 8.0)?;

        // Every active key RoPE position and every query RoPE position MUST be strictly bounded
        // inside [0, sink_tokens + top_k_landmarks + window_size) even at 10M+ logical tokens!
        assert!(!res.active_view.rope_positions.is_empty());
        for &rp in &res.active_view.rope_positions {
            assert!(
                rp < max_bound,
                "key rope_pos {rp} exceeded O(1) bound {max_bound} at 10M logical tokens"
            );
        }
        for &qp in &res.q_rope_positions {
            assert!(
                qp < max_bound,
                "query rope_pos {qp} exceeded O(1) bound {max_bound} at 10M logical tokens"
            );
        }
        // Logical positions really did reach >10M while RoPE positions stayed < 160!
        let max_logical = *res.active_view.logical_positions.last().unwrap();
        let max_k_rope = *res.active_view.rope_positions.last().unwrap();
        let max_q_rope = *res.q_rope_positions.last().unwrap();
        assert!(max_logical > 10_000_000);
        assert!(max_k_rope < max_bound);
        println!(
            "[RoPE 10M] total_tokens_seen={} max_logical_pos={} max_k_rope_pos={} max_q_rope_pos={} bound={}",
            cache.total_tokens_seen(),
            max_logical,
            max_k_rope,
            max_q_rope,
            max_bound
        );

        // Verify RoPE apply + inverse is exact orthogonal identity.
        let orig: Vec<f32> = (0..64).map(|i| (i as f32 * 0.23).sin()).collect();
        let mut rotated = orig.clone();
        apply_rope_in_place(&mut rotated, 123_456, 32, 10_000_000.0, false);
        assert!((l2_norm_f32(&orig) - l2_norm_f32(&rotated)).abs() < 1e-5);
        // Tail dims 32..64 are untouched by partial rotary dim 32.
        assert_eq!(&orig[32..], &rotated[32..]);
        unrotate_rope_in_place(&mut rotated, 123_456, 32, 10_000_000.0);
        let max_err = orig
            .iter()
            .zip(rotated.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-5, "RoPE round-trip error {max_err}");
        Ok(())
    }

    #[test]
    fn test_zen7_40_layer_hybrid_ram_savings_1m_tokens() {
        let cfg = UnlimitedQsaConfig::zen7_window(8_192);
        let dims = Zen7ArchDims::default();
        assert_eq!(dims.kv_layers, 10);
        assert_eq!(dims.gdn_layers, 30);

        let est_100k = estimate_zen7_kv_bytes(
            dims.kv_layers,
            dims.kv_heads,
            dims.kv_head_dim,
            100_000,
            DType::BF16,
            &cfg,
        );
        let est_1m = estimate_zen7_kv_bytes(
            dims.kv_layers,
            dims.kv_heads,
            dims.kv_head_dim,
            1_048_576,
            DType::BF16,
            &cfg,
        );
        let est_10m = estimate_zen7_kv_bytes(
            dims.kv_layers,
            dims.kv_heads,
            dims.kv_head_dim,
            10_485_760,
            DType::BF16,
            &cfg,
        );

        // Linear 1M BF16 KV = 10 layers * 2 (K+V) * 2 heads * 256 dim * 2 B * 1,048,576 = 20.0 GiB
        assert_eq!(est_1m.linear_kv_bytes, 20 * 1024 * 1024 * 1024);

        // Unlimited QSA-SW is strictly constant across 100K, 1M, and 10M tokens!
        assert_eq!(
            est_100k.unlimited_qsa_kv_bytes,
            est_1m.unlimited_qsa_kv_bytes
        );
        assert_eq!(
            est_1m.unlimited_qsa_kv_bytes,
            est_10m.unlimited_qsa_kv_bytes
        );
        assert_eq!(
            est_1m.total_hybrid_constant_bytes(),
            est_10m.total_hybrid_constant_bytes()
        );
        assert_eq!(est_1m.constant_slots_per_layer, 16 + 8_192 + 1_024);

        // Well under 2 GiB (actually ~262 MiB total including 30 GDN layers + 10 QSA-SW layers!)
        let two_gib = 2 * 1024 * 1024 * 1024;
        assert!(est_1m.total_unlimited_qsa_attention_bytes() < two_gib);
        assert!(est_1m.total_hybrid_constant_bytes() < two_gib);
        assert!(est_1m.kv_savings_ratio() > 0.985);
        assert!(est_1m.kv_compression_factor() > 100.0);
        println!(
            "[Zen 7 40L Hybrid (30 GDN + 10 QSA) BF16 W=8192 S=16 L=1024] linear_100k={:.2}MiB linear_1m={:.2}GiB linear_10m={:.2}GiB | qsa_sw_kv={:.2}MiB routing={:.2}MiB attn_total={:.2}MiB gdn_30L={:.2}MiB hybrid_total={:.2}MiB (slots/layer={}, savings_1m={:.2}%, compression_1m={:.1}x)",
            est_100k.linear_kv_bytes as f64 / (1024.0 * 1024.0),
            est_1m.linear_kv_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            est_10m.linear_kv_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            est_1m.unlimited_qsa_kv_bytes as f64 / (1024.0 * 1024.0),
            est_1m.landmark_routing_bytes as f64 / (1024.0 * 1024.0),
            est_1m.total_unlimited_qsa_attention_bytes() as f64 / (1024.0 * 1024.0),
            est_1m.gdn_recurrent_bytes as f64 / (1024.0 * 1024.0),
            est_1m.total_hybrid_constant_bytes() as f64 / (1024.0 * 1024.0),
            est_1m.constant_slots_per_layer,
            est_1m.kv_savings_ratio() * 100.0,
            est_1m.kv_compression_factor()
        );
    }

    #[test]
    fn test_eviction_absorber_receives_every_evicted_block_zero_dropped_tokens() -> Result<()> {
        let cfg = UnlimitedQsaConfig::default()
            .with_sink_tokens(8)
            .with_window_size(64)
            .with_landmark_budget(16)
            .with_block_size(16)
            .with_top_k_landmarks(4);
        let mut cache = UnlimitedQsaCache::new_for_layer(cfg, 7, 2, 8)?;
        let recorded = Arc::new(Mutex::new(Vec::<EvictedKvBlock>::new()));
        cache.set_eviction_absorber(Box::new(RecordingAbsorber {
            blocks: Arc::clone(&recorded),
        }));

        // Stream 2,500 tokens across varied chunk sizes (decode=1, mixed prefill chunks)
        let chunk_sizes = [1usize, 7, 33, 128, 300, 1, 15, 64, 1951];
        let mut next_pos = 0usize;
        for &c_len in &chunk_sizes {
            let mut k_data = vec![0.0f32; 2 * c_len * 8];
            let mut v_data = vec![0.0f32; 2 * c_len * 8];
            for t in 0..c_len {
                let p = next_pos + t;
                for h in 0..2 {
                    k_data[(h * c_len + t) * 8] = p as f32;
                    v_data[(h * c_len + t) * 8] = (p as f32) * 2.0;
                }
            }
            let kt = Tensor::from_vec(k_data, (1, 2, c_len, 8), &Device::Cpu)?;
            let vt = Tensor::from_vec(v_data, (1, 2, c_len, 8), &Device::Cpu)?;
            cache.append(&kt, &vt)?;
            next_pos += c_len;
        }
        assert_eq!(next_pos, 2_500);
        assert_eq!(cache.total_tokens_seen(), 2_500);

        let blocks = recorded.lock().unwrap();
        assert!(!blocks.is_empty());

        // Verify exact contiguity, layer tag, zero dropped tokens, and exact payload integrity!
        let mut expected_start = 8usize; // immediately after `sink_tokens = 8`
        let mut total_absorbed = 0usize;
        for blk in blocks.iter() {
            assert_eq!(blk.layer_idx, 7);
            assert_eq!(blk.start_pos, expected_start);
            assert_eq!(blk.end_pos, blk.start_pos + blk.token_count);
            assert!(blk.token_count > 0);
            for t in 0..blk.token_count {
                let p = (blk.start_pos + t) as f32;
                let off = t * (blk.num_kv_heads * blk.head_dim);
                assert_eq!(blk.keys[off], p);
                assert_eq!(blk.values[off], p * 2.0);
            }
            // Also verify `to_tensors` helper shape
            let (tk, tv) = blk.to_tensors(&Device::Cpu)?;
            assert_eq!(tk.dims(), &[1, 2, blk.token_count, 8]);
            assert_eq!(tv.dims(), &[1, 2, blk.token_count, 8]);

            expected_start = blk.end_pos;
            total_absorbed += blk.token_count;
        }
        assert_eq!(total_absorbed, cache.total_evicted_tokens());
        assert_eq!(
            cache.sink_len() + total_absorbed + cache.window_len(),
            cache.total_tokens_seen()
        );
        Ok(())
    }

    #[test]
    fn test_sinks_pinned_forever_across_evictions() -> Result<()> {
        let cfg = UnlimitedQsaConfig::default()
            .with_sink_tokens(8)
            .with_window_size(32)
            .with_landmark_budget(16)
            .with_block_size(8);
        let mut cache = UnlimitedQsaCache::new(cfg, 2, 16)?;

        let mut expected_sinks = Vec::new();
        for pos in 0..5_000usize {
            let mut k = vec![0.0f32; 32];
            let mut v = vec![0.0f32; 32];
            k[0] = pos as f32 + 100.0;
            v[0] = -(pos as f32) - 100.0;
            if pos < 8 {
                expected_sinks.push((k.clone(), v.clone()));
            }
            cache.append_token_slices(&k, &v)?;
        }

        assert_eq!(cache.sink_len(), 8);
        for (i, (ek, ev)) in expected_sinks.iter().enumerate() {
            let (ak, av) = cache.sink_token_kv(i).expect("sink must stay pinned");
            assert_eq!(ak, ek.as_slice(), "sink {i} key mutated");
            assert_eq!(av, ev.as_slice(), "sink {i} value mutated");
        }
        Ok(())
    }

    #[test]
    fn test_exact_dense_equivalence_before_eviction() -> Result<()> {
        let (h_q, h_kv, seq_len, d) = (8, 2, 24, 16);
        let cfg = UnlimitedQsaConfig::default()
            .with_sink_tokens(4)
            .with_window_size(64)
            .with_landmark_budget(16)
            .with_block_size(8)
            .with_top_k_landmarks(4)
            .with_rope_reindex(false);
        let mut cache = UnlimitedQsaCache::new(cfg, h_kv, d)?;

        let q_data: Vec<f32> = (0..h_q * seq_len * d)
            .map(|i| ((i as f32) * 0.19).sin() * 0.7)
            .collect();
        let k_data: Vec<f32> = (0..h_kv * seq_len * d)
            .map(|i| ((i as f32) * 0.31 + 0.5).cos() * 0.8)
            .collect();
        let v_data: Vec<f32> = (0..h_kv * seq_len * d)
            .map(|i| ((i as f32) * 0.43 + 1.1).sin() * 0.9)
            .collect();
        let q = Tensor::from_vec(q_data, (1, h_q, seq_len, d), &Device::Cpu)?;
        let k = Tensor::from_vec(k_data, (1, h_kv, seq_len, d), &Device::Cpu)?;
        let v = Tensor::from_vec(v_data, (1, h_kv, seq_len, d), &Device::Cpu)?;

        cache.append(&k, &v)?;
        assert_eq!(cache.landmark_len(), 0);
        assert_eq!(cache.total_evicted_tokens(), 0);

        let scale = 1.0 / (d as f32).sqrt();
        let uq_out = cache.attend_unlimited_qsa(&q, scale)?.output;

        // Reference causal eager SDPA
        let mut mask = vec![0.0f32; seq_len * seq_len];
        for i in 0..seq_len {
            for j in (i + 1)..seq_len {
                mask[i * seq_len + j] = f32::NEG_INFINITY;
            }
        }
        let mask_t = Tensor::from_vec(mask, (1, 1, seq_len, seq_len), &Device::Cpu)?;
        let sdpa_params = SdpaParams {
            n_kv_groups: h_q / h_kv,
            softcap: None,
            softmax_scale: scale,
            sliding_window: None,
            sinks: None,
        };
        let k_rep = crate::attention::repeat_kv(k, sdpa_params.n_kv_groups)?;
        let v_rep = crate::attention::repeat_kv(v, sdpa_params.n_kv_groups)?;
        let ref_out =
            crate::attention::naive_sdpa(&q, &k_rep, &v_rep, Some(&mask_t), &sdpa_params)?;

        let diff = uq_out
            .sub(&ref_out)?
            .abs()?
            .flatten_all()?
            .max(0)?
            .to_scalar::<f32>()?;
        assert!(diff < 1e-5, "pre-eviction dense equivalence diff={diff}");
        Ok(())
    }

    #[test]
    fn test_causal_masking_during_chunked_prefill_no_future_leakage() -> Result<()> {
        let cfg = UnlimitedQsaConfig::default()
            .with_sink_tokens(4)
            .with_window_size(32)
            .with_landmark_budget(8)
            .with_block_size(8)
            .with_top_k_landmarks(4)
            .with_rope_reindex(true)
            .with_rotary_dim(8);

        let (h_q, h_kv, seq_len, d) = (4, 2, 16, 16);
        let q_data: Vec<f32> = (0..h_q * seq_len * d)
            .map(|i| ((i as f32) * 0.17).sin())
            .collect();
        let k_data: Vec<f32> = (0..h_kv * seq_len * d)
            .map(|i| ((i as f32) * 0.29).cos())
            .collect();
        let v_data_a: Vec<f32> = (0..h_kv * seq_len * d)
            .map(|i| ((i as f32) * 0.37).sin())
            .collect();
        let mut v_data_b = v_data_a.clone();
        // Perturb ONLY future positions >= 10
        for h in 0..h_kv {
            for t in 10..seq_len {
                for j in 0..d {
                    v_data_b[(h * seq_len + t) * d + j] += 50.0;
                }
            }
        }

        let q = Tensor::from_vec(q_data, (1, h_q, seq_len, d), &Device::Cpu)?;
        let k = Tensor::from_vec(k_data, (1, h_kv, seq_len, d), &Device::Cpu)?;
        let va = Tensor::from_vec(v_data_a, (1, h_kv, seq_len, d), &Device::Cpu)?;
        let vb = Tensor::from_vec(v_data_b, (1, h_kv, seq_len, d), &Device::Cpu)?;

        let mut cache_a = UnlimitedQsaCache::new(cfg.clone(), h_kv, d)?;
        let mut cache_b = UnlimitedQsaCache::new(cfg, h_kv, d)?;
        cache_a.append(&k, &va)?;
        cache_b.append(&k, &vb)?;

        let out_a = cache_a.attend_unlimited_qsa(&q, 0.25)?.output;
        let out_b = cache_b.attend_unlimited_qsa(&q, 0.25)?.output;

        // Positions 0..10 must be identical (zero future leakage)!
        let prefix_diff = out_a
            .narrow(2, 0, 10)?
            .sub(&out_b.narrow(2, 0, 10)?)?
            .abs()?
            .flatten_all()?
            .max(0)?
            .to_scalar::<f32>()?;
        assert!(
            prefix_diff < 1e-6,
            "future leaked into prefix: {prefix_diff}"
        );

        // Positions 10..16 must differ since their values were perturbed.
        let suffix_diff = out_a
            .narrow(2, 10, 6)?
            .sub(&out_b.narrow(2, 10, 6)?)?
            .abs()?
            .flatten_all()?
            .max(0)?
            .to_scalar::<f32>()?;
        assert!(suffix_diff > 1.0, "perturbed suffix did not affect output");
        Ok(())
    }

    #[test]
    fn test_landmark_pool_eviction_fifo_vs_importance_weighted() -> Result<()> {
        let num_kv_heads = 2;
        let head_dim = 32;
        let base_cfg = UnlimitedQsaConfig::default()
            .with_sink_tokens(4)
            .with_window_size(32)
            .with_landmark_budget(8)
            .with_block_size(8)
            .with_top_k_landmarks(4);

        let mut fifo_cache = UnlimitedQsaCache::new(
            base_cfg
                .clone()
                .with_eviction_policy(LandmarkEvictionPolicy::Fifo),
            num_kv_heads,
            head_dim,
        )?;
        let mut imp_cache = UnlimitedQsaCache::new(
            base_cfg.with_eviction_policy(LandmarkEvictionPolicy::ImportanceWeighted),
            num_kv_heads,
            head_dim,
        )?;

        let (needle_k, needle_v) = needle_kv(num_kv_heads, head_dim);
        let needle_pos = 6; // Inside the very first evicted block [4..12)

        // Generate 30+ evicted blocks (far exceeding `landmark_budget = 8`)
        for pos in 0..320usize {
            let (k, v) = if pos == needle_pos {
                (needle_k.clone(), needle_v.clone())
            } else {
                haystack_kv(pos, num_kv_heads, head_dim)
            };
            fifo_cache.append_token_slices(&k, &v)?;
            imp_cache.append_token_slices(&k, &v)?;
        }

        assert_eq!(fifo_cache.landmark_len(), 8);
        assert_eq!(imp_cache.landmark_len(), 8);
        assert!(fifo_cache.total_landmarks_evicted() > 0);
        assert!(imp_cache.total_landmarks_evicted() > 0);

        let fifo_has_needle = fifo_cache
            .landmarks()
            .iter()
            .any(|lm| lm.start_pos <= needle_pos && needle_pos < lm.end_pos);
        let imp_has_needle = imp_cache
            .landmarks()
            .iter()
            .any(|lm| lm.start_pos <= needle_pos && needle_pos < lm.end_pos);

        assert!(
            !fifo_has_needle,
            "FIFO must have rotated out the earliest landmark once pool overflowed"
        );
        assert!(
            imp_has_needle,
            "ImportanceWeighted must retain the high-salience needle landmark within bounded budget"
        );
        Ok(())
    }

    fn global_test_lock() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
        LOCK.get_or_init(|| Mutex::new(())).lock().unwrap()
    }

    struct ClearUnlimitedQsaOnDrop;
    impl Drop for ClearUnlimitedQsaOnDrop {
        fn drop(&mut self) {
            UnlimitedQsaConfig::clear();
        }
    }

    #[test]
    fn test_global_opt_in_default_none_and_install_clear() {
        let _guard = global_test_lock();
        let _cleanup = ClearUnlimitedQsaOnDrop;
        UnlimitedQsaConfig::clear();
        assert!(UnlimitedQsaConfig::global().is_none());
        assert!(crate::attention::LsaConfig::default()
            .unlimited_qsa
            .is_none());
        assert!(!crate::attention::LsaConfig::default().allows_sliding_window_composition());

        let cfg = UnlimitedQsaConfig::zen7_window(4_096);
        cfg.clone().install();
        let installed = UnlimitedQsaConfig::global().expect("installed config");
        assert_eq!(*installed, cfg);
        assert!(crate::attention::LsaConfig::default().allows_sliding_window_composition());

        UnlimitedQsaConfig::clear();
        assert!(UnlimitedQsaConfig::global().is_none());
    }

    #[test]
    fn test_lsa_config_unlimited_qsa_builder_validation_and_serde() {
        let _guard = global_test_lock();
        let _cleanup = ClearUnlimitedQsaOnDrop;
        UnlimitedQsaConfig::clear();

        let base = crate::attention::LsaConfig::zen7();
        assert!(base.unlimited_qsa.is_none());
        assert!(!base.allows_sliding_window_composition());
        assert!(base.validate().is_ok());

        let with_uq = base
            .clone()
            .with_unlimited_qsa(UnlimitedQsaConfig::zen7_window(4_096));
        assert!(with_uq.allows_sliding_window_composition());
        assert!(with_uq.validate().is_ok());

        // Round-trip JSON serialization preserves `unlimited_qsa` cleanly
        let json = serde_json::to_string(&with_uq).unwrap();
        let parsed: crate::attention::LsaConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed, with_uq);

        // Invalid nested `UnlimitedQsaConfig` fails `LsaConfig::validate()`
        let bad = base.with_unlimited_qsa(UnlimitedQsaConfig::default().with_window_size(0));
        assert!(bad.validate().is_err());
    }

    #[test]
    fn test_sdpa_run_attention_composes_sliding_window_with_unlimited_qsa() -> Result<()> {
        let _guard = global_test_lock();
        let _cleanup = ClearUnlimitedQsaOnDrop;
        UnlimitedQsaConfig::clear();

        let (h_q, h_kv, kv_len, d) = (4, 2, 160, 32);
        let q_data: Vec<f32> = (0..h_q * 1 * d)
            .map(|i| ((i as f32) * 0.17).sin())
            .collect();
        let k_data: Vec<f32> = (0..h_kv * kv_len * d)
            .map(|i| ((i as f32) * 0.23).cos())
            .collect();
        let v_data: Vec<f32> = (0..h_kv * kv_len * d)
            .map(|i| ((i as f32) * 0.31).sin())
            .collect();
        let q = Tensor::from_vec(q_data, (1, h_q, 1, d), &Device::Cpu)?;
        let k = Tensor::from_vec(k_data, (1, h_kv, kv_len, d), &Device::Cpu)?;
        let v = Tensor::from_vec(v_data, (1, h_kv, kv_len, d), &Device::Cpu)?;

        let sdpa_params = SdpaParams {
            n_kv_groups: h_q / h_kv,
            softcap: None,
            softmax_scale: 1.0 / (d as f32).sqrt(),
            sliding_window: Some(32),
            sinks: None,
        };

        // 1. Baseline (disabled = None): runs standard sliding-window SDPA untouched.
        let baseline = crate::attention::Sdpa.run_attention(
            &q,
            &k,
            &v,
            &crate::attention::AttentionMask::None,
            None,
            &sdpa_params,
        )?;
        assert_eq!(baseline.dims(), &[1, h_q, 1, d]);

        // 2. Opt-in Unlimited QSA-SW enabled alongside `sliding_window: Some(32)`:
        // composes sinks + Top-K evicted landmarks + sliding window without mutual exclusion!
        let uq_cfg = UnlimitedQsaConfig::default()
            .with_sink_tokens(4)
            .with_window_size(64) // clamped to min(64, sliding_window=32) = 32
            .with_landmark_budget(32)
            .with_block_size(8)
            .with_top_k_landmarks(4)
            .with_rope_reindex(true)
            .with_rotary_dim(8);
        uq_cfg.clone().install();

        let composed = crate::attention::Sdpa.run_attention(
            &q,
            &k,
            &v,
            &crate::attention::AttentionMask::None,
            None,
            &sdpa_params,
        )?;
        assert_eq!(composed.dims(), &[1, h_q, 1, d]);
        let direct = unlimited_qsa_sdpa(&q, &k, &v, &sdpa_params, &uq_cfg.with_window_size(32))?;
        let diff = composed
            .sub(&direct)?
            .abs()?
            .flatten_all()?
            .max(0)?
            .to_scalar::<f32>()?;
        assert!(
            diff < 1e-6,
            "Sdpa::run_attention with UnlimitedQsaConfig must dispatch to unlimited_qsa_sdpa (diff={diff})"
        );
        Ok(())
    }

    #[test]
    fn test_unlimited_qsa_gqa_multi_head_needle_routing() -> Result<()> {
        let (h_q, h_kv, head_dim) = (8, 2, 64);
        let cfg = UnlimitedQsaConfig::default()
            .with_sink_tokens(4)
            .with_window_size(32)
            .with_landmark_budget(64)
            .with_block_size(8)
            .with_top_k_landmarks(4)
            .with_rope_reindex(true)
            .with_rotary_dim(16);
        let mut cache = UnlimitedQsaCache::new(cfg, h_kv, head_dim)?;
        let (needle_k, needle_v) = needle_kv(h_kv, head_dim);
        let needle_pos = 10;

        for pos in 0..400usize {
            let (k, v) = if pos == needle_pos {
                (needle_k.clone(), needle_v.clone())
            } else {
                haystack_kv(pos, h_kv, head_dim)
            };
            cache.append_token_slices(&k, &v)?;
        }

        // Only query head 0 searches for the needle; heads 1..8 query the local haystack.
        let mut q_data = vec![0.0f32; h_q * head_dim];
        q_data[0..head_dim].copy_from_slice(&needle_k[0..head_dim]);
        let (local_k, _) = haystack_kv(399, h_kv, head_dim);
        for qh in 1..h_q {
            let kv_h = qh / (h_q / h_kv);
            q_data[qh * head_dim..(qh + 1) * head_dim]
                .copy_from_slice(&local_k[kv_h * head_dim..(kv_h + 1) * head_dim]);
        }
        let q = Tensor::from_vec(q_data, (1, h_q, 1, head_dim), &Device::Cpu)?;
        let res = cache.attend_unlimited_qsa(&q, 1.0 / (head_dim as f32).sqrt())?;
        assert_eq!(res.output.dims(), &[1, h_q, 1, head_dim]);

        // Head 0 must strongly recover the needle's value vector!
        let head0_out: Vec<f32> = res.output.narrow(1, 0, 1)?.flatten_all()?.to_vec1()?;
        let head0_cos = cosine_sim(&head0_out, &needle_v[0..head_dim]);
        assert!(
            head0_cos > 0.95,
            "GQA head 0 must recover evicted needle, got cos={head0_cos:.4}"
        );
        Ok(())
    }

    #[test]
    fn test_chunk_larger_than_window_streaming_integrity() -> Result<()> {
        let cfg = UnlimitedQsaConfig::default()
            .with_sink_tokens(4)
            .with_window_size(32)
            .with_landmark_budget(16)
            .with_block_size(8)
            .with_top_k_landmarks(4);
        let mut cache = UnlimitedQsaCache::new(cfg.clone(), 2, 16)?;
        let recorded = Arc::new(Mutex::new(Vec::<EvictedKvBlock>::new()));
        cache.set_eviction_absorber(Box::new(RecordingAbsorber {
            blocks: Arc::clone(&recorded),
        }));

        // Single huge prefill chunk 15x larger than window_size!
        let chunk_len = 500;
        let k = Tensor::ones((1, 2, chunk_len, 16), DType::F32, &Device::Cpu)?;
        let v = Tensor::ones((1, 2, chunk_len, 16), DType::F32, &Device::Cpu)?;
        cache.append(&k, &v)?;

        assert_eq!(cache.total_tokens_seen(), 500);
        assert_eq!(cache.sink_len(), 4);
        assert!(cache.window_len() <= 32);
        assert_eq!(cache.landmark_len(), 16);
        assert_eq!(cache.allocated_slots(), cfg.max_stored_slots());
        let absorbed_tokens: usize = recorded.lock().unwrap().iter().map(|b| b.token_count).sum();
        assert_eq!(absorbed_tokens, cache.total_evicted_tokens());
        assert_eq!(cache.sink_len() + absorbed_tokens + cache.window_len(), 500);
        Ok(())
    }

    #[test]
    fn test_unlimited_qsa_sdpa_composes_with_sliding_window_and_rope_reindex() -> Result<()> {
        let (h_q, h_kv, kv_len, d) = (4, 2, 192, 32);
        let cfg = UnlimitedQsaConfig::default()
            .with_sink_tokens(4)
            .with_window_size(32)
            .with_landmark_budget(32)
            .with_block_size(8)
            .with_top_k_landmarks(4)
            .with_rope_reindex(true)
            .with_rotary_dim(8);

        let q_data: Vec<f32> = (0..h_q * 4 * d)
            .map(|i| ((i as f32) * 0.13).sin())
            .collect();
        let k_data: Vec<f32> = (0..h_kv * kv_len * d)
            .map(|i| ((i as f32) * 0.21).cos())
            .collect();
        let v_data: Vec<f32> = (0..h_kv * kv_len * d)
            .map(|i| ((i as f32) * 0.27).sin())
            .collect();
        let q = Tensor::from_vec(q_data, (1, h_q, 4, d), &Device::Cpu)?;
        let k = Tensor::from_vec(k_data, (1, h_kv, kv_len, d), &Device::Cpu)?;
        let v = Tensor::from_vec(v_data, (1, h_kv, kv_len, d), &Device::Cpu)?;

        let sdpa_params = SdpaParams {
            n_kv_groups: h_q / h_kv,
            softcap: None,
            softmax_scale: 1.0 / (d as f32).sqrt(),
            sliding_window: Some(32),
            sinks: None,
        };
        let out = unlimited_qsa_sdpa(&q, &k, &v, &sdpa_params, &cfg)?;
        assert_eq!(out.dims(), &[1, h_q, 4, d]);
        let vals: Vec<f32> = out.flatten_all()?.to_vec1()?;
        assert!(vals.iter().all(|x| x.is_finite()));
        Ok(())
    }
}
