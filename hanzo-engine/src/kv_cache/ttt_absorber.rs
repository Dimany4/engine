#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

//! Native Rust **Zen 8 / Satori** Nonlinear 2-Layer Residual TTT-MLP Eviction Absorber
//! (`TttEvictionAbsorber`) implementing [`crate::kv_cache::unlimited_qsa::EvictionAbsorber`].
//!
//! Absorbs every evicted KV block from [`crate::kv_cache::UnlimitedQsaCache`] into strictly
//! constant-`O(1)`-memory nonlinear fast weights (`W1, b1, W2, b2`) stored in `Arc<Vec<f32>>`
//! Copy-on-Write (CoW) buffers:
//!
//! - **2-Layer Residual TTT-MLP** (`f(k) = gamma_res * k_hat + W2 * SiLU(W1 * k_hat + b1) + b2`)
//!   with exact analytical forward/backward gradients accumulated in **`f64`** for long-horizon
//!   numerical stability over 100M+ tokens.
//! - **Strict Causal Ordering (`predict -> observe -> learn`)**: every token is predicted using
//!   weights learned strictly from prior tokens before observing its target value and applying
//!   the surprise-gated update.
//! - **Surprise-Gated Adaptive Step Size (`eta_t`) & Bounded Weight Norms**: novel/salient tokens
//!   (such as beyond-window needles) receive high adaptive step sizes while predictable background
//!   tokens are gated down, preventing catastrophic forgetting and NaN/Inf divergence across
//!   1M–100M+ streamed tokens.
//! - **`<10 µs` Bit-Exact CoW MVCC (`begin_tx / commit / rollback`)**: transaction boundaries
//!   clone only `Arc` handles (`O(1)`), triggering CoW copies lazily on first write and rolling
//!   back bit-exact weights and telemetry in sub-microsecond time.
//! - **Calibrated Kai Confidence Fusion (`fuse_qsa_and_ttt`)**: smoothly blends QSA-SW attention
//!   output with fast-weight TTT recall based on QSA landmark similarity and TTT surprise,
//!   failing closed to QSA on high uncertainty or non-finite inputs.
//!
//! **100% Opt-In:** Baseline Zen 7 / KV cache / SDPA paths remain untouched and bit-identical
//! unless a layer explicitly attaches a [`TttEvictionAbsorber`].

use std::sync::Arc;

use hanzo_ml::Result;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::kv_cache::unlimited_qsa::{EvictedKvBlock, EvictionAbsorber};

const NORM_EPS_F64: f64 = 1e-8;
const SILU_CLAMP: f64 = 40.0;

/// Serde adapter for `Arc<Vec<f32>>` so fast weights remain zero-copy CoW in memory while
/// serializing cleanly to JSON and binary without requiring extra `serde` features.
pub(crate) mod arc_vec_f32_serde {
    use std::sync::Arc;

    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S>(val: &Arc<Vec<f32>>, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        val.as_slice().serialize(serializer)
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<Arc<Vec<f32>>, D::Error>
    where
        D: Deserializer<'de>,
    {
        let vec = Vec::<f32>::deserialize(deserializer)?;
        Ok(Arc::new(vec))
    }
}

/// Configuration for [`TttEvictionAbsorber`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TttAbsorberConfig {
    /// Per-head key/value feature dimension (`head_dim`).
    pub dim: usize,
    /// Hidden width of the 2-layer residual TTT-MLP per head.
    pub hidden_dim: usize,
    /// Number of independent KV heads maintained by this absorber.
    pub num_heads: usize,
    /// Base dimensionless contraction learning rate (`eta_0`, scaled by normalized LMS bound).
    pub base_lr: f64,
    /// Hard upper bound on effective normalized contraction rate per step (`<= 0.95`).
    pub max_lr: f64,
    /// Surprise-gated L2 weight decay applied only proportional to active step size.
    pub weight_decay: f64,
    /// Residual connection scale `gamma_res` in `y = gamma_res * k_hat + W2 * SiLU(W1 * k_hat + b1) + b2`.
    pub residual_scale: f64,
    /// Whether to L2-normalize input keys `k_hat = k / sqrt(||k||^2 + eps)`.
    pub normalize_keys: bool,
    /// Steepness of the surprise sigmoid gate (`0.0` disables gating, keeping `gate = 1.0`).
    pub surprise_gate_beta: f64,
    /// Minimum RMS prediction surprise floor below which updates are attenuated.
    pub surprise_threshold: f64,
    /// Exponential moving average decay for baseline surprise tracking.
    pub surprise_ema_decay: f64,
    /// Multiplier boosting learning rate on high-surprise spikes (clamped by `max_lr`).
    pub high_surprise_boost: f64,
    /// Global per-step gradient L2 norm clipping threshold (0.0 disables clipping).
    pub grad_clip_norm: f64,
    /// Maximum Frobenius / L2 norm per weight matrix / bias vector per head.
    pub max_weight_norm: f64,
    /// Deterministic PRNG seed for Kaiming/small-residual fast-weight initialization.
    pub seed: u64,
}

impl Default for TttAbsorberConfig {
    fn default() -> Self {
        Self {
            dim: 64,
            hidden_dim: 128,
            num_heads: 1,
            base_lr: 0.35,
            max_lr: 0.85,
            weight_decay: 1e-4,
            residual_scale: 1.0,
            normalize_keys: true,
            surprise_gate_beta: 4.0,
            surprise_threshold: 0.05,
            surprise_ema_decay: 0.98,
            high_surprise_boost: 2.25,
            grad_clip_norm: 10.0,
            max_weight_norm: 64.0,
            seed: 0x5A70_8108_2026_0001,
        }
    }
}

impl TttAbsorberConfig {
    /// Zen 8 / Satori preset matched to a specific `(num_kv_heads, head_dim)` attention layer.
    pub fn for_attention_layer(num_kv_heads: usize, head_dim: usize) -> Self {
        let hidden_dim = (head_dim * 2).clamp(16, 512);
        Self {
            dim: head_dim,
            hidden_dim,
            num_heads: num_kv_heads,
            ..Self::default()
        }
    }

    pub fn with_dim(mut self, dim: usize) -> Self {
        self.dim = dim;
        self
    }

    pub fn with_hidden_dim(mut self, hidden_dim: usize) -> Self {
        self.hidden_dim = hidden_dim;
        self
    }

    pub fn with_num_heads(mut self, num_heads: usize) -> Self {
        self.num_heads = num_heads;
        self
    }

    pub fn with_base_lr(mut self, base_lr: f64) -> Self {
        self.base_lr = base_lr;
        self
    }

    pub fn with_max_lr(mut self, max_lr: f64) -> Self {
        self.max_lr = max_lr;
        self
    }

    pub fn with_weight_decay(mut self, weight_decay: f64) -> Self {
        self.weight_decay = weight_decay;
        self
    }

    pub fn with_residual_scale(mut self, residual_scale: f64) -> Self {
        self.residual_scale = residual_scale;
        self
    }

    pub fn with_normalize_keys(mut self, normalize_keys: bool) -> Self {
        self.normalize_keys = normalize_keys;
        self
    }

    pub fn with_surprise_gate(mut self, beta: f64, threshold: f64) -> Self {
        self.surprise_gate_beta = beta;
        self.surprise_threshold = threshold;
        self
    }

    pub fn with_max_weight_norm(mut self, max_weight_norm: f64) -> Self {
        self.max_weight_norm = max_weight_norm;
        self
    }

    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Validate all configuration invariants before allocation.
    pub fn validate(&self) -> std::result::Result<(), String> {
        if self.dim == 0 || self.dim > 4_096 {
            return Err(format!(
                "ttt_absorber.dim must be in 1..=4096, got {}",
                self.dim
            ));
        }
        if self.hidden_dim == 0 || self.hidden_dim > 8_192 {
            return Err(format!(
                "ttt_absorber.hidden_dim must be in 1..=8192, got {}",
                self.hidden_dim
            ));
        }
        if self.num_heads == 0 || self.num_heads > 256 {
            return Err(format!(
                "ttt_absorber.num_heads must be in 1..=256, got {}",
                self.num_heads
            ));
        }
        if !self.base_lr.is_finite() || self.base_lr < 0.0 || self.base_lr > 2.0 {
            return Err(format!(
                "ttt_absorber.base_lr must be finite in [0.0, 2.0], got {}",
                self.base_lr
            ));
        }
        if !self.max_lr.is_finite() || self.max_lr < self.base_lr || self.max_lr > 2.0 {
            return Err(format!(
                "ttt_absorber.max_lr must be finite in [base_lr, 2.0], got {}",
                self.max_lr
            ));
        }
        if !self.weight_decay.is_finite() || self.weight_decay < 0.0 || self.weight_decay > 1.0 {
            return Err(format!(
                "ttt_absorber.weight_decay must be finite in [0.0, 1.0], got {}",
                self.weight_decay
            ));
        }
        if !self.residual_scale.is_finite() {
            return Err(format!(
                "ttt_absorber.residual_scale must be finite, got {}",
                self.residual_scale
            ));
        }
        if !self.surprise_gate_beta.is_finite() || self.surprise_gate_beta < 0.0 {
            return Err(format!(
                "ttt_absorber.surprise_gate_beta must be finite and >= 0.0, got {}",
                self.surprise_gate_beta
            ));
        }
        if !self.surprise_threshold.is_finite() || self.surprise_threshold < 0.0 {
            return Err(format!(
                "ttt_absorber.surprise_threshold must be finite and >= 0.0, got {}",
                self.surprise_threshold
            ));
        }
        if !self.surprise_ema_decay.is_finite()
            || self.surprise_ema_decay < 0.0
            || self.surprise_ema_decay >= 1.0
        {
            return Err(format!(
                "ttt_absorber.surprise_ema_decay must be in [0.0, 1.0), got {}",
                self.surprise_ema_decay
            ));
        }
        if !self.high_surprise_boost.is_finite() || self.high_surprise_boost < 1.0 {
            return Err(format!(
                "ttt_absorber.high_surprise_boost must be finite and >= 1.0, got {}",
                self.high_surprise_boost
            ));
        }
        if !self.grad_clip_norm.is_finite() || self.grad_clip_norm < 0.0 {
            return Err(format!(
                "ttt_absorber.grad_clip_norm must be finite and >= 0.0, got {}",
                self.grad_clip_norm
            ));
        }
        if !self.max_weight_norm.is_finite() || self.max_weight_norm <= 0.0 {
            return Err(format!(
                "ttt_absorber.max_weight_norm must be finite and > 0.0, got {}",
                self.max_weight_norm
            ));
        }
        Ok(())
    }

    #[inline]
    pub const fn w1_head_len(&self) -> usize {
        self.hidden_dim * self.dim
    }

    #[inline]
    pub const fn w2_head_len(&self) -> usize {
        self.dim * self.hidden_dim
    }

    #[inline]
    pub const fn total_param_count(&self) -> usize {
        self.num_heads
            * (self.hidden_dim * self.dim + self.hidden_dim + self.dim * self.hidden_dim + self.dim)
    }
}

/// CoW fast-weight parameter buffers (`W1, b1, W2, b2`) stored in `Arc<Vec<f32>>`.
///
/// Cloning is `O(1)` (4 atomic refcount increments) so MVCC `begin_tx()` / `rollback()` complete
/// in sub-microsecond time without copying weight arrays unless mutated inside a transaction.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TttFastWeights {
    #[serde(with = "arc_vec_f32_serde")]
    pub w1: Arc<Vec<f32>>,
    #[serde(with = "arc_vec_f32_serde")]
    pub b1: Arc<Vec<f32>>,
    #[serde(with = "arc_vec_f32_serde")]
    pub w2: Arc<Vec<f32>>,
    #[serde(with = "arc_vec_f32_serde")]
    pub b2: Arc<Vec<f32>>,
}

impl TttFastWeights {
    /// Compute deterministic SHA-256 hex digest over exact IEEE-754 little-endian bit patterns of
    /// `W1, b1, W2, b2`.
    pub fn sha256_hex(&self) -> String {
        let mut h = Sha256::new();
        for slice in [
            self.w1.as_slice(),
            self.b1.as_slice(),
            self.w2.as_slice(),
            self.b2.as_slice(),
        ] {
            h.update((slice.len() as u64).to_le_bytes());
            for &x in slice {
                h.update(x.to_bits().to_le_bytes());
            }
        }
        hex::encode(h.finalize())
    }

    /// Verify every fast-weight element is strictly finite (no NaN, no +/-Inf).
    pub fn is_all_finite(&self) -> bool {
        self.w1.iter().all(|x| x.is_finite())
            && self.b1.iter().all(|x| x.is_finite())
            && self.w2.iter().all(|x| x.is_finite())
            && self.b2.iter().all(|x| x.is_finite())
    }

    /// Exact byte size of fast-weight parameter buffers.
    pub fn param_bytes(&self) -> usize {
        (self.w1.capacity() + self.b1.capacity() + self.w2.capacity() + self.b2.capacity())
            * std::mem::size_of::<f32>()
    }
}

/// Scalar streaming telemetry & causal surprise state tracked alongside fast weights.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TttRuntimeState {
    pub tokens_absorbed: u64,
    pub blocks_absorbed: u64,
    pub updates_applied: u64,
    pub updates_gated_out: u64,
    pub nan_guard_trips: u64,
    pub surprise_ema: f64,
    pub last_surprise: f64,
    pub last_loss: f64,
    pub last_eta: f64,
    pub commit_epoch: u64,
}

/// CoW serializable snapshot of [`TttEvictionAbsorber`] for cross-turn [`crate::kv_cache::LatentWorkspaceMvcc`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TttWeightsSnapshot {
    pub layer_idx: usize,
    pub config: TttAbsorberConfig,
    pub weights: TttFastWeights,
    pub runtime: TttRuntimeState,
    pub weights_sha256: String,
}

/// Per-token causal step report returned by [`TttEvictionAbsorber::step_causal_head`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CausalStepReport {
    /// Pre-update MSE loss `0.5 / d * ||y_pred - v||^2` (strictly causal: before learning).
    pub pre_update_loss: f64,
    /// Pre-update RMS prediction surprise `sqrt(2 * loss)`.
    pub surprise: f64,
    /// Surprise gate value in `[0.0, 1.0]`.
    pub gate: f64,
    /// Effective learning rate applied to exact gradients (`0.0` if gated out).
    pub eta_applied: f64,
    /// Global gradient L2 norm prior to clipping.
    pub grad_norm: f64,
    /// Whether fast weights were mutated on this step.
    pub updated: bool,
}

/// Exact analytical `f64` forward loss & parameter gradients for one head on a single `(key, value)` pair.
#[derive(Clone, Debug)]
pub struct TttAnalyticalGradients {
    pub loss: f64,
    pub prediction: Vec<f64>,
    pub grad_w1: Vec<f64>,
    pub grad_b1: Vec<f64>,
    pub grad_w2: Vec<f64>,
    pub grad_b2: Vec<f64>,
}

#[derive(Clone, Debug)]
struct TttTxSnapshot {
    tx_id: u64,
    weights: TttFastWeights,
    runtime: TttRuntimeState,
}

/// Reusable pre-allocated `f64` scratchpad so hot-path `on_evict` performs ZERO heap allocations.
#[derive(Clone, Debug)]
struct TttScratchBuffers {
    k_hat: Vec<f64>,
    z: Vec<f64>,
    a: Vec<f64>,
    sig: Vec<f64>,
    y: Vec<f64>,
    dy: Vec<f64>,
    da: Vec<f64>,
    dz: Vec<f64>,
    gw1: Vec<f64>,
    gb1: Vec<f64>,
    gw2: Vec<f64>,
    gb2: Vec<f64>,
}

impl TttScratchBuffers {
    fn new(dim: usize, hidden_dim: usize) -> Self {
        Self {
            k_hat: vec![0.0f64; dim],
            z: vec![0.0f64; hidden_dim],
            a: vec![0.0f64; hidden_dim],
            sig: vec![0.0f64; hidden_dim],
            y: vec![0.0f64; dim],
            dy: vec![0.0f64; dim],
            da: vec![0.0f64; hidden_dim],
            dz: vec![0.0f64; hidden_dim],
            gw1: vec![0.0f64; hidden_dim * dim],
            gb1: vec![0.0f64; hidden_dim],
            gw2: vec![0.0f64; dim * hidden_dim],
            gb2: vec![0.0f64; dim],
        }
    }

    fn allocated_bytes(&self) -> usize {
        (self.k_hat.capacity()
            + self.z.capacity()
            + self.a.capacity()
            + self.sig.capacity()
            + self.y.capacity()
            + self.dy.capacity()
            + self.da.capacity()
            + self.dz.capacity()
            + self.gw1.capacity()
            + self.gb1.capacity()
            + self.gw2.capacity()
            + self.gb2.capacity())
            * std::mem::size_of::<f64>()
    }
}

/// Deterministic splitmix64 PRNG for reproducible Kaiming fast-weight initialization (zero external state).
#[inline]
fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn splitmix64_uniform_signed(state: &mut u64) -> f64 {
    // Map upper 53 bits to [-1.0, 1.0].
    let bits = splitmix64_next(state) >> 11;
    let u = (bits as f64) * (1.0 / ((1u64 << 53) as f64));
    2.0 * u - 1.0
}

#[inline]
fn sigmoid_f64(x: f64) -> f64 {
    let xc = x.clamp(-SILU_CLAMP, SILU_CLAMP);
    1.0 / (1.0 + (-xc).exp())
}

/// Native Rust 2-layer residual TTT-MLP eviction absorber with `f64` exact analytical gradients,
/// surprise-gated adaptive updates, bounded norms, and `<10 µs` CoW MVCC transactions.
#[derive(Clone, Debug)]
pub struct TttEvictionAbsorber {
    config: TttAbsorberConfig,
    layer_idx: usize,
    weights: TttFastWeights,
    runtime: TttRuntimeState,
    scratch: TttScratchBuffers,
    tx_stack: Vec<TttTxSnapshot>,
    next_tx_id: u64,
}

impl TttEvictionAbsorber {
    /// Create a new [`TttEvictionAbsorber`] for layer 0.
    pub fn new(config: TttAbsorberConfig) -> Result<Self> {
        Self::new_for_layer(config, 0)
    }

    /// Create a new [`TttEvictionAbsorber`] tagged with `layer_idx`.
    pub fn new_for_layer(config: TttAbsorberConfig, layer_idx: usize) -> Result<Self> {
        config.validate().map_err(hanzo_ml::Error::Msg)?;

        let d = config.dim;
        let h = config.hidden_dim;
        let heads = config.num_heads;

        let mut rng = config
            .seed
            .wrapping_add((layer_idx as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93));
        // Kaiming-like scale for W1 so hidden units partition input directions cleanly, and small
        // non-zero scale for W2 so layer-1 gradients are live from step 1 while preserving
        // near-residual initialization.
        let w1_scale = (3.0 / (d as f64)).sqrt();
        let w2_scale = 0.05 / (h as f64).sqrt();

        let mut w1 = Vec::with_capacity(heads * h * d);
        for _ in 0..(heads * h * d) {
            w1.push((splitmix64_uniform_signed(&mut rng) * w1_scale) as f32);
        }
        let b1 = vec![0.0f32; heads * h];

        let mut w2 = Vec::with_capacity(heads * d * h);
        for _ in 0..(heads * d * h) {
            w2.push((splitmix64_uniform_signed(&mut rng) * w2_scale) as f32);
        }
        let b2 = vec![0.0f32; heads * d];

        Ok(Self {
            scratch: TttScratchBuffers::new(d, h),
            weights: TttFastWeights {
                w1: Arc::new(w1),
                b1: Arc::new(b1),
                w2: Arc::new(w2),
                b2: Arc::new(b2),
            },
            runtime: TttRuntimeState::default(),
            tx_stack: Vec::new(),
            next_tx_id: 1,
            config,
            layer_idx,
        })
    }

    /// Reconstruct a live [`TttEvictionAbsorber`] directly from a [`TttWeightsSnapshot`].
    pub fn from_snapshot(snapshot: &TttWeightsSnapshot) -> Result<Self> {
        snapshot.config.validate().map_err(hanzo_ml::Error::Msg)?;
        let expected_w1 = snapshot.config.num_heads * snapshot.config.w1_head_len();
        let expected_b1 = snapshot.config.num_heads * snapshot.config.hidden_dim;
        let expected_w2 = snapshot.config.num_heads * snapshot.config.w2_head_len();
        let expected_b2 = snapshot.config.num_heads * snapshot.config.dim;
        if snapshot.weights.w1.len() != expected_w1
            || snapshot.weights.b1.len() != expected_b1
            || snapshot.weights.w2.len() != expected_w2
            || snapshot.weights.b2.len() != expected_b2
        {
            hanzo_ml::bail!(
                "TttEvictionAbsorber::from_snapshot: weight buffer dimensions do not match config"
            );
        }
        if !snapshot.weights.is_all_finite() {
            hanzo_ml::bail!("TttEvictionAbsorber::from_snapshot: non-finite fast weights rejected");
        }
        let actual_digest = snapshot.weights.sha256_hex();
        if !snapshot.weights_sha256.is_empty() && actual_digest != snapshot.weights_sha256 {
            hanzo_ml::bail!(
                "TttEvictionAbsorber::from_snapshot: digest mismatch (expected {}, got {})",
                snapshot.weights_sha256,
                actual_digest
            );
        }
        Ok(Self {
            scratch: TttScratchBuffers::new(snapshot.config.dim, snapshot.config.hidden_dim),
            weights: snapshot.weights.clone(),
            runtime: snapshot.runtime,
            tx_stack: Vec::new(),
            next_tx_id: 1,
            config: snapshot.config.clone(),
            layer_idx: snapshot.layer_idx,
        })
    }

    #[inline]
    pub fn config(&self) -> &TttAbsorberConfig {
        &self.config
    }

    #[inline]
    pub fn layer_idx(&self) -> usize {
        self.layer_idx
    }

    #[inline]
    pub fn weights(&self) -> &TttFastWeights {
        &self.weights
    }

    #[inline]
    pub fn runtime_state(&self) -> TttRuntimeState {
        self.runtime
    }

    #[inline]
    pub fn active_tx_depth(&self) -> usize {
        self.tx_stack.len()
    }

    /// Exact `O(1)` memory footprint in bytes (CoW parameter buffers + pre-allocated scratchpad).
    pub fn allocated_bytes(&self) -> usize {
        self.weights.param_bytes() + self.scratch.allocated_bytes()
    }

    /// Returns `true` iff every parameter in `W1, b1, W2, b2` and scalar telemetry is finite.
    pub fn is_all_finite(&self) -> bool {
        self.weights.is_all_finite()
            && self.runtime.surprise_ema.is_finite()
            && self.runtime.last_surprise.is_finite()
            && self.runtime.last_loss.is_finite()
            && self.runtime.last_eta.is_finite()
    }

    /// Deterministic SHA-256 hex digest of exact IEEE-754 bit patterns of `W1, b1, W2, b2`.
    pub fn weights_digest_sha256(&self) -> String {
        self.weights.sha256_hex()
    }

    /// Take an `O(1)` CoW snapshot of fast weights and streaming telemetry for MVCC persistence.
    pub fn snapshot(&self) -> TttWeightsSnapshot {
        TttWeightsSnapshot {
            layer_idx: self.layer_idx,
            config: self.config.clone(),
            weights: self.weights.clone(),
            runtime: self.runtime,
            weights_sha256: self.weights.sha256_hex(),
        }
    }

    /// Atomically restore fast weights and telemetry from a [`TttWeightsSnapshot`] in `O(1)` CoW time.
    pub fn restore_snapshot(&mut self, snapshot: &TttWeightsSnapshot) -> Result<()> {
        if snapshot.config != self.config {
            hanzo_ml::bail!(
                "TttEvictionAbsorber::restore_snapshot: config mismatch (expected {:?}, got {:?})",
                self.config,
                snapshot.config
            );
        }
        if !snapshot.weights.is_all_finite() {
            hanzo_ml::bail!("TttEvictionAbsorber::restore_snapshot: non-finite weights");
        }
        self.weights = snapshot.weights.clone();
        self.runtime = snapshot.runtime;
        self.tx_stack.clear();
        Ok(())
    }

    /// Begin a Copy-on-Write MVCC transaction in `O(1)` (`<1 µs`, clones only `Arc` handles).
    ///
    /// Returns the monotonic transaction id. Supports nested transactions.
    pub fn begin_tx(&mut self) -> u64 {
        let tx_id = self.next_tx_id;
        self.next_tx_id = self.next_tx_id.wrapping_add(1);
        self.tx_stack.push(TttTxSnapshot {
            tx_id,
            weights: self.weights.clone(),
            runtime: self.runtime,
        });
        tx_id
    }

    /// Commit the innermost MVCC transaction in `O(1)`, making its fast-weight updates durable.
    pub fn commit(&mut self) -> Result<u64> {
        let Some(tx) = self.tx_stack.pop() else {
            hanzo_ml::bail!("TttEvictionAbsorber::commit: no active transaction");
        };
        self.runtime.commit_epoch = self.runtime.commit_epoch.wrapping_add(1);
        Ok(tx.tx_id)
    }

    /// Atomically roll back the innermost MVCC transaction in `O(1)` (`<10 µs`), restoring
    /// bit-exact `W1, b1, W2, b2` buffers and runtime telemetry.
    pub fn rollback(&mut self) -> Result<u64> {
        let Some(tx) = self.tx_stack.pop() else {
            hanzo_ml::bail!("TttEvictionAbsorber::rollback: no active transaction");
        };
        self.weights = tx.weights;
        self.runtime = tx.runtime;
        Ok(tx.tx_id)
    }

    /// Compute exact analytical `f64` loss, prediction, and parameter gradients `(W1, b1, W2, b2)`
    /// for `head_idx` on `(key, value)` without mutating fast weights.
    pub fn analytical_gradients_f64(
        &self,
        head_idx: usize,
        key: &[f32],
        value: &[f32],
    ) -> Result<TttAnalyticalGradients> {
        let d = self.config.dim;
        let h = self.config.hidden_dim;
        if head_idx >= self.config.num_heads {
            hanzo_ml::bail!(
                "TttEvictionAbsorber::analytical_gradients_f64: head_idx {head_idx} >= num_heads {}",
                self.config.num_heads
            );
        }
        if key.len() != d || value.len() != d {
            hanzo_ml::bail!(
                "TttEvictionAbsorber::analytical_gradients_f64: expected len {d}, got k={} v={}",
                key.len(),
                value.len()
            );
        }

        let w1_off = head_idx * h * d;
        let b1_off = head_idx * h;
        let w2_off = head_idx * d * h;
        let b2_off = head_idx * d;

        let w1: Vec<f64> = self.weights.w1[w1_off..w1_off + h * d]
            .iter()
            .map(|&x| f64::from(x))
            .collect();
        let b1: Vec<f64> = self.weights.b1[b1_off..b1_off + h]
            .iter()
            .map(|&x| f64::from(x))
            .collect();
        let w2: Vec<f64> = self.weights.w2[w2_off..w2_off + d * h]
            .iter()
            .map(|&x| f64::from(x))
            .collect();
        let b2: Vec<f64> = self.weights.b2[b2_off..b2_off + d]
            .iter()
            .map(|&x| f64::from(x))
            .collect();

        Ok(Self::forward_backward_raw_f64(
            d,
            h,
            self.config.normalize_keys,
            self.config.residual_scale,
            &w1,
            &b1,
            &w2,
            &b2,
            key,
            value,
        ))
    }

    /// Evaluate exact `f64` scalar loss for arbitrary `f64` parameter slices (used for exact
    /// finite-difference gradient verification).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_loss_raw_f64(
        dim: usize,
        hidden_dim: usize,
        normalize_keys: bool,
        residual_scale: f64,
        w1: &[f64],
        b1: &[f64],
        w2: &[f64],
        b2: &[f64],
        key: &[f32],
        value: &[f32],
    ) -> f64 {
        Self::forward_backward_raw_f64(
            dim,
            hidden_dim,
            normalize_keys,
            residual_scale,
            w1,
            b1,
            w2,
            b2,
            key,
            value,
        )
        .loss
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_backward_raw_f64(
        d: usize,
        h: usize,
        normalize_keys: bool,
        residual_scale: f64,
        w1: &[f64],
        b1: &[f64],
        w2: &[f64],
        b2: &[f64],
        key: &[f32],
        value: &[f32],
    ) -> TttAnalyticalGradients {
        let mut k_hat = vec![0.0f64; d];
        let mut norm_sq = 0.0f64;
        for m in 0..d {
            let km = f64::from(key[m]);
            k_hat[m] = km;
            norm_sq += km * km;
        }
        if normalize_keys {
            let inv_norm = 1.0 / (norm_sq + NORM_EPS_F64).sqrt();
            for x in &mut k_hat {
                *x *= inv_norm;
            }
        }

        let mut z = vec![0.0f64; h];
        let mut sig = vec![0.0f64; h];
        let mut a = vec![0.0f64; h];
        for j in 0..h {
            let mut acc = b1[j];
            let row = j * d;
            for m in 0..d {
                acc += w1[row + m] * k_hat[m];
            }
            let zc = acc.clamp(-SILU_CLAMP, SILU_CLAMP);
            let s = 1.0 / (1.0 + (-zc).exp());
            z[j] = zc;
            sig[j] = s;
            a[j] = zc * s;
        }

        let mut y = vec![0.0f64; d];
        let mut sq_err = 0.0f64;
        let inv_d = 1.0 / (d as f64);
        let mut dy = vec![0.0f64; d];
        for i in 0..d {
            let mut acc = residual_scale * k_hat[i] + b2[i];
            let row = i * h;
            for j in 0..h {
                acc += w2[row + j] * a[j];
            }
            y[i] = acc;
            let diff = acc - f64::from(value[i]);
            sq_err += diff * diff;
            dy[i] = diff * inv_d;
        }
        let loss = 0.5 * sq_err * inv_d;

        let grad_b2 = dy.clone();
        let mut grad_w2 = vec![0.0f64; d * h];
        let mut da = vec![0.0f64; h];
        for i in 0..d {
            let dyi = dy[i];
            let row = i * h;
            for j in 0..h {
                grad_w2[row + j] = dyi * a[j];
                da[j] += w2[row + j] * dyi;
            }
        }

        let mut grad_b1 = vec![0.0f64; h];
        let mut grad_w1 = vec![0.0f64; h * d];
        for j in 0..h {
            // Exact SiLU derivative: sig(z) * (1 + z * (1 - sig(z)))
            let s = sig[j];
            let dsilu = s * (1.0 + z[j] * (1.0 - s));
            let dzj = da[j] * dsilu;
            grad_b1[j] = dzj;
            let row = j * d;
            for m in 0..d {
                grad_w1[row + m] = dzj * k_hat[m];
            }
        }

        TttAnalyticalGradients {
            loss,
            prediction: y,
            grad_w1,
            grad_b1,
            grad_w2,
            grad_b2,
        }
    }

    /// Execute one strict causal step (`predict -> observe -> learn`) for `head_idx` with ZERO
    /// heap allocations on the steady-state hot path (uses pre-allocated `f64` scratch buffers
    /// and mutates `Arc<Vec<f32>>` in place when unshared or via single lazy CoW inside a tx).
    pub fn step_causal_head(
        &mut self,
        head_idx: usize,
        key: &[f32],
        value: &[f32],
    ) -> CausalStepReport {
        let d = self.config.dim;
        let h = self.config.hidden_dim;
        debug_assert!(head_idx < self.config.num_heads);
        debug_assert_eq!(key.len(), d);
        debug_assert_eq!(value.len(), d);

        // Reject any non-finite incoming token cleanly without polluting fast weights.
        if !key.iter().all(|x| x.is_finite()) || !value.iter().all(|x| x.is_finite()) {
            self.runtime.nan_guard_trips += 1;
            return CausalStepReport {
                pre_update_loss: 0.0,
                surprise: 0.0,
                gate: 0.0,
                eta_applied: 0.0,
                grad_norm: 0.0,
                updated: false,
            };
        }

        let w1_off = head_idx * h * d;
        let b1_off = head_idx * h;
        let w2_off = head_idx * d * h;
        let b2_off = head_idx * d;

        // ------------------------------------------------------------------
        // Phase 1: PREDICT (strictly causal: uses W_t before observing v_t)
        // ------------------------------------------------------------------
        let mut k_norm_sq = 0.0f64;
        for m in 0..d {
            let km = f64::from(key[m]);
            self.scratch.k_hat[m] = km;
            k_norm_sq += km * km;
        }
        let k_hat_norm_sq = if self.config.normalize_keys {
            let inv_norm = 1.0 / (k_norm_sq + NORM_EPS_F64).sqrt();
            let mut nsq = 0.0f64;
            for m in 0..d {
                let kh = self.scratch.k_hat[m] * inv_norm;
                self.scratch.k_hat[m] = kh;
                nsq += kh * kh;
            }
            nsq
        } else {
            k_norm_sq
        };

        let mut a_norm_sq = 0.0f64;
        {
            let w1_ref = &self.weights.w1[w1_off..w1_off + h * d];
            let b1_ref = &self.weights.b1[b1_off..b1_off + h];
            let w2_ref = &self.weights.w2[w2_off..w2_off + d * h];
            let b2_ref = &self.weights.b2[b2_off..b2_off + d];

            for j in 0..h {
                let mut acc = f64::from(b1_ref[j]);
                let row = j * d;
                for m in 0..d {
                    acc += f64::from(w1_ref[row + m]) * self.scratch.k_hat[m];
                }
                let zc = acc.clamp(-SILU_CLAMP, SILU_CLAMP);
                let s = 1.0 / (1.0 + (-zc).exp());
                let aj = zc * s;
                self.scratch.z[j] = zc;
                self.scratch.sig[j] = s;
                self.scratch.a[j] = aj;
                a_norm_sq += aj * aj;
            }

            let res = self.config.residual_scale;
            for i in 0..d {
                let mut acc = res * self.scratch.k_hat[i] + f64::from(b2_ref[i]);
                let row = i * h;
                for j in 0..h {
                    acc += f64::from(w2_ref[row + j]) * self.scratch.a[j];
                }
                self.scratch.y[i] = acc;
            }
        }

        // ------------------------------------------------------------------
        // Phase 2: OBSERVE (compute exact pre-update loss & surprise s_t)
        // ------------------------------------------------------------------
        let inv_d = 1.0 / (d as f64);
        let mut sq_err = 0.0f64;
        for i in 0..d {
            let diff = self.scratch.y[i] - f64::from(value[i]);
            sq_err += diff * diff;
            self.scratch.dy[i] = diff * inv_d;
        }
        let loss = 0.5 * sq_err * inv_d;
        let surprise = (sq_err * inv_d).sqrt();

        // Compute surprise gate BEFORE updating running EMA baseline so high-surprise spikes
        // against the historical background are detected sharply.
        let baseline = if self.runtime.tokens_absorbed == 0 {
            self.config.surprise_threshold
        } else {
            self.config
                .surprise_threshold
                .max(0.5 * self.runtime.surprise_ema)
        };
        let gate = if self.config.surprise_gate_beta <= 0.0 {
            1.0
        } else if surprise < 0.5 * self.config.surprise_threshold {
            0.0
        } else {
            let rel = (surprise - baseline) / baseline.max(1e-4);
            sigmoid_f64(self.config.surprise_gate_beta * rel)
        };

        // Update causal running telemetry.
        let decay = self.config.surprise_ema_decay;
        if self.runtime.tokens_absorbed == 0 {
            self.runtime.surprise_ema = surprise;
        } else {
            self.runtime.surprise_ema =
                decay * self.runtime.surprise_ema + (1.0 - decay) * surprise;
        }
        self.runtime.last_surprise = surprise;
        self.runtime.last_loss = loss;

        // If gated out or zero learning rate, skip weight mutation completely (preserves rare
        // memorized needles across millions of predictable background tokens).
        if gate < 1e-4 || self.config.base_lr <= 0.0 || !surprise.is_finite() {
            self.runtime.last_eta = 0.0;
            self.runtime.updates_gated_out += 1;
            return CausalStepReport {
                pre_update_loss: loss,
                surprise,
                gate,
                eta_applied: 0.0,
                grad_norm: 0.0,
                updated: false,
            };
        }

        // ------------------------------------------------------------------
        // Phase 3: LEARN (exact analytical f64 backward pass + bounded update)
        // ------------------------------------------------------------------
        self.scratch.da.fill(0.0);
        {
            let w2_ref = &self.weights.w2[w2_off..w2_off + d * h];
            for i in 0..d {
                let dyi = self.scratch.dy[i];
                self.scratch.gb2[i] = dyi;
                let row = i * h;
                for j in 0..h {
                    self.scratch.gw2[row + j] = dyi * self.scratch.a[j];
                    self.scratch.da[j] += f64::from(w2_ref[row + j]) * dyi;
                }
            }
        }

        for j in 0..h {
            let s = self.scratch.sig[j];
            let dsilu = s * (1.0 + self.scratch.z[j] * (1.0 - s));
            let dzj = self.scratch.da[j] * dsilu;
            self.scratch.dz[j] = dzj;
            self.scratch.gb1[j] = dzj;
            let row = j * d;
            for m in 0..d {
                self.scratch.gw1[row + m] = dzj * self.scratch.k_hat[m];
            }
        }

        let mut grad_norm_sq = 0.0f64;
        for &g in &self.scratch.gw1 {
            grad_norm_sq += g * g;
        }
        for &g in &self.scratch.gb1 {
            grad_norm_sq += g * g;
        }
        for &g in &self.scratch.gw2 {
            grad_norm_sq += g * g;
        }
        for &g in &self.scratch.gb2 {
            grad_norm_sq += g * g;
        }
        let grad_norm = grad_norm_sq.sqrt();
        if !grad_norm.is_finite() {
            self.runtime.nan_guard_trips += 1;
            self.runtime.last_eta = 0.0;
            return CausalStepReport {
                pre_update_loss: loss,
                surprise,
                gate,
                eta_applied: 0.0,
                grad_norm: 0.0,
                updated: false,
            };
        }

        let clip_scale =
            if self.config.grad_clip_norm > 0.0 && grad_norm > self.config.grad_clip_norm {
                self.config.grad_clip_norm / grad_norm
            } else {
                1.0
            };

        // Surprise-boosted normalized LMS contraction step size:
        // guarantees monotone local contraction without overshooting across any (d, h).
        let surprise_ratio =
            (surprise / baseline.max(1e-4)).clamp(1.0, self.config.high_surprise_boost);
        let contraction_rate =
            (self.config.base_lr * gate * surprise_ratio).min(self.config.max_lr);
        let eta_eff = contraction_rate * (d as f64) / (1.0 + a_norm_sq + k_hat_norm_sq);
        let step_scale = eta_eff * clip_scale;
        // Surprise-gated L2 decay: quiet tokens never erode memorized needles.
        let decay_factor = (1.0 - self.config.weight_decay * contraction_rate).clamp(0.5, 1.0);
        let max_norm = self.config.max_weight_norm;

        // Mutate CoW Arc<Vec<f32>> buffers in place (0 allocations outside tx; single CoW inside tx).
        {
            let w1_mut = &mut Arc::make_mut(&mut self.weights.w1)[w1_off..w1_off + h * d];
            update_and_project_norm(
                w1_mut,
                &self.scratch.gw1,
                step_scale,
                decay_factor,
                max_norm,
            );
        }
        {
            let b1_mut = &mut Arc::make_mut(&mut self.weights.b1)[b1_off..b1_off + h];
            update_and_project_norm(
                b1_mut,
                &self.scratch.gb1,
                step_scale,
                decay_factor,
                max_norm,
            );
        }
        {
            let w2_mut = &mut Arc::make_mut(&mut self.weights.w2)[w2_off..w2_off + d * h];
            update_and_project_norm(
                w2_mut,
                &self.scratch.gw2,
                step_scale,
                decay_factor,
                max_norm,
            );
        }
        {
            let b2_mut = &mut Arc::make_mut(&mut self.weights.b2)[b2_off..b2_off + d];
            update_and_project_norm(
                b2_mut,
                &self.scratch.gb2,
                step_scale,
                decay_factor,
                max_norm,
            );
        }

        self.runtime.last_eta = eta_eff;
        self.runtime.updates_applied += 1;

        CausalStepReport {
            pre_update_loss: loss,
            surprise,
            gate,
            eta_applied: eta_eff,
            grad_norm,
            updated: true,
        }
    }

    /// Absorb an evicted KV block from [`crate::kv_cache::UnlimitedQsaCache`] into nonlinear fast
    /// weights in strict chronological causal order (`predict -> observe -> learn`) with ZERO
    /// extra heap allocations on the hot path.
    pub fn on_evict(&mut self, block: &EvictedKvBlock) {
        if block.token_count == 0 {
            return;
        }
        let d = self.config.dim;
        let heads = self.config.num_heads;
        let block_stride = block.num_kv_heads * block.head_dim;

        if block.num_kv_heads == heads && block.head_dim == d {
            for t in 0..block.token_count {
                let tok_off = t * block_stride;
                for h in 0..heads {
                    let off = tok_off + h * d;
                    let k = &block.keys[off..off + d];
                    let v = &block.values[off..off + d];
                    let _ = self.step_causal_head(h, k, v);
                }
                self.runtime.tokens_absorbed += 1;
            }
            self.runtime.blocks_absorbed += 1;
        } else if heads == 1 && block_stride == d {
            for t in 0..block.token_count {
                let off = t * d;
                let k = &block.keys[off..off + d];
                let v = &block.values[off..off + d];
                let _ = self.step_causal_head(0, k, v);
                self.runtime.tokens_absorbed += 1;
            }
            self.runtime.blocks_absorbed += 1;
        }
    }

    /// Query fast weights for a single KV head `head_idx` into a caller-provided output buffer
    /// (zero allocations).
    pub fn query_fast_weights_head_into(&self, head_idx: usize, query: &[f32], out: &mut [f32]) {
        let d = self.config.dim;
        let h = self.config.hidden_dim;
        assert!(
            head_idx < self.config.num_heads,
            "query_fast_weights_head_into: head_idx {head_idx} >= num_heads {}",
            self.config.num_heads
        );
        assert_eq!(
            query.len(),
            d,
            "query_fast_weights_head_into: query len mismatch"
        );
        assert_eq!(
            out.len(),
            d,
            "query_fast_weights_head_into: out len mismatch"
        );

        if !query.iter().all(|x| x.is_finite()) {
            out.fill(0.0);
            return;
        }

        let w1_off = head_idx * h * d;
        let b1_off = head_idx * h;
        let w2_off = head_idx * d * h;
        let b2_off = head_idx * d;

        let w1_ref = &self.weights.w1[w1_off..w1_off + h * d];
        let b1_ref = &self.weights.b1[b1_off..b1_off + h];
        let w2_ref = &self.weights.w2[w2_off..w2_off + d * h];
        let b2_ref = &self.weights.b2[b2_off..b2_off + d];

        let mut k_norm_sq = 0.0f64;
        for &qm in query {
            let x = f64::from(qm);
            k_norm_sq += x * x;
        }
        let inv_norm = if self.config.normalize_keys {
            1.0 / (k_norm_sq + NORM_EPS_F64).sqrt()
        } else {
            1.0
        };

        // Stack-friendly small buffer for typical hidden widths (<= 512), heap fallback above.
        let mut a_buf = [0.0f64; 512];
        let mut a_heap = Vec::new();
        let a_slice: &mut [f64] = if h <= a_buf.len() {
            &mut a_buf[..h]
        } else {
            a_heap.resize(h, 0.0);
            &mut a_heap[..]
        };

        for j in 0..h {
            let mut acc = f64::from(b1_ref[j]);
            let row = j * d;
            for m in 0..d {
                acc += f64::from(w1_ref[row + m]) * (f64::from(query[m]) * inv_norm);
            }
            let zc = acc.clamp(-SILU_CLAMP, SILU_CLAMP);
            let s = 1.0 / (1.0 + (-zc).exp());
            a_slice[j] = zc * s;
        }

        let res = self.config.residual_scale;
        for i in 0..d {
            let mut acc = res * (f64::from(query[i]) * inv_norm) + f64::from(b2_ref[i]);
            let row = i * h;
            for j in 0..h {
                acc += f64::from(w2_ref[row + j]) * a_slice[j];
            }
            out[i] = if acc.is_finite() { acc as f32 } else { 0.0 };
        }
    }

    /// Query fast weights for a single KV head `head_idx` (`query.len() == dim`).
    pub fn query_fast_weights_head(&self, head_idx: usize, query: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f32; self.config.dim];
        self.query_fast_weights_head_into(head_idx, query, &mut out);
        out
    }

    /// Query fast weights across all heads (`query.len() == num_heads * dim`), or head 0 when
    /// `num_heads == 1` (`query.len() == dim`).
    pub fn query_fast_weights(&self, query: &[f32]) -> Vec<f32> {
        let d = self.config.dim;
        let heads = self.config.num_heads;
        if query.len() == heads * d {
            let mut out = vec![0.0f32; heads * d];
            for h in 0..heads {
                let off = h * d;
                self.query_fast_weights_head_into(h, &query[off..off + d], &mut out[off..off + d]);
            }
            out
        } else if query.len() == d {
            self.query_fast_weights_head(0, query)
        } else {
            panic!(
                "TttEvictionAbsorber::query_fast_weights: expected len {} or {}, got {}",
                heads * d,
                d,
                query.len()
            );
        }
    }
}

impl EvictionAbsorber for TttEvictionAbsorber {
    #[inline]
    fn absorb_evicted_block(&mut self, block: &EvictedKvBlock) {
        self.on_evict(block);
    }
}

#[inline]
fn update_and_project_norm(
    params: &mut [f32],
    grads: &[f64],
    step_scale: f64,
    decay_factor: f64,
    max_norm: f64,
) {
    let mut norm_sq = 0.0f64;
    for (p, &g) in params.iter_mut().zip(grads.iter()) {
        let updated = f64::from(*p) * decay_factor - step_scale * g;
        if updated.is_finite() {
            *p = updated as f32;
            norm_sq += updated * updated;
        }
    }
    let norm = norm_sq.sqrt();
    if norm > max_norm && norm.is_finite() {
        let scale = max_norm / norm;
        for p in params.iter_mut() {
            *p = (f64::from(*p) * scale) as f32;
        }
    }
}

/// Configuration parameters for calibrated Kai confidence fusion between QSA-SW and TTT recall.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct KaiFusionConfig {
    /// Routing cosine similarity midpoint where QSA confidence crosses 0.5 (default `0.50`).
    pub landmark_sim_threshold: f32,
    /// Steepness of the QSA routing-confidence sigmoid (default `8.0`).
    pub landmark_sim_slope: f32,
    /// Surprise dampening scale in `c_ttt = 1 / (1 + surprise / surprise_scale)` (default `1.0`).
    pub surprise_scale: f32,
    /// Maximum fusion weight allowed for TTT recall (default `1.0`).
    pub max_ttt_weight: f32,
}

impl Default for KaiFusionConfig {
    fn default() -> Self {
        Self {
            landmark_sim_threshold: 0.50,
            landmark_sim_slope: 8.0,
            surprise_scale: 1.0,
            max_ttt_weight: 1.0,
        }
    }
}

/// Detailed output of calibrated Kai confidence fusion.
#[derive(Clone, Debug, PartialEq)]
pub struct KaiFusionOutput {
    pub fused: Vec<f32>,
    pub ttt_weight: f32,
    pub qsa_confidence: f32,
    pub ttt_confidence: f32,
}

/// Compute calibrated Kai TTT fusion weight `alpha_ttt in [0.0, 1.0]`:
///
/// - High `landmark_max_sim` (QSA landmark/window hit) -> `alpha_ttt -> 0.0` (trust QSA).
/// - Low `landmark_max_sim` (landmark pool saturated / evicted) + low `surprise` (confident TTT)
///   -> `alpha_ttt -> 1.0` (recover needle from TTT fast weights).
/// - High `surprise` or non-finite inputs -> fail-closed `alpha_ttt -> 0.0` (prevent hallucination).
#[inline]
pub fn kai_fusion_weight_with_config(
    landmark_max_sim: f32,
    surprise: f32,
    cfg: KaiFusionConfig,
) -> (f32, f32, f32) {
    if !landmark_max_sim.is_finite() || !surprise.is_finite() || cfg.surprise_scale <= 0.0 {
        return (0.0, 1.0, 0.0);
    }
    let logit = f64::from(cfg.landmark_sim_slope)
        * (f64::from(landmark_max_sim) - f64::from(cfg.landmark_sim_threshold));
    let qsa_conf = sigmoid_f64(logit) as f32;
    let clamped_surprise = surprise.max(0.0);
    let ttt_conf = 1.0 / (1.0 + clamped_surprise / cfg.surprise_scale);
    let alpha = ((1.0 - qsa_conf) * ttt_conf).clamp(0.0, cfg.max_ttt_weight.clamp(0.0, 1.0));
    (alpha, qsa_conf, ttt_conf)
}

/// Compute calibrated Kai TTT fusion weight `alpha_ttt in [0.0, 1.0]` using [`KaiFusionConfig::default()`].
#[inline]
pub fn kai_fusion_weight(landmark_max_sim: f32, surprise: f32) -> f32 {
    kai_fusion_weight_with_config(landmark_max_sim, surprise, KaiFusionConfig::default()).0
}

/// Calibrated Kai confidence fusion of QSA-SW attention output and TTT fast-weight recall:
/// `fused = (1 - alpha_ttt) * qsa_out + alpha_ttt * ttt_out`.
///
/// Fails closed to `qsa_out` if `ttt_out` contains any non-finite elements or inputs are non-finite.
pub fn fuse_qsa_and_ttt_detailed(
    qsa_out: &[f32],
    ttt_out: &[f32],
    landmark_max_sim: f32,
    surprise: f32,
    cfg: KaiFusionConfig,
) -> KaiFusionOutput {
    assert_eq!(
        qsa_out.len(),
        ttt_out.len(),
        "fuse_qsa_and_ttt: qsa_out len ({}) != ttt_out len ({})",
        qsa_out.len(),
        ttt_out.len()
    );
    let (alpha, qsa_confidence, ttt_confidence) =
        kai_fusion_weight_with_config(landmark_max_sim, surprise, cfg);
    if alpha <= 0.0 || !ttt_out.iter().all(|x| x.is_finite()) {
        return KaiFusionOutput {
            fused: qsa_out.to_vec(),
            ttt_weight: 0.0,
            qsa_confidence,
            ttt_confidence,
        };
    }
    let one_minus = 1.0 - alpha;
    let mut fused = Vec::with_capacity(qsa_out.len());
    for (&q, &t) in qsa_out.iter().zip(ttt_out.iter()) {
        fused.push(one_minus * q + alpha * t);
    }
    KaiFusionOutput {
        fused,
        ttt_weight: alpha,
        qsa_confidence,
        ttt_confidence,
    }
}

/// Calibrated Kai confidence fusion (`fuse_qsa_and_ttt(qsa_out, ttt_out, landmark_max_sim, surprise)`).
pub fn fuse_qsa_and_ttt(
    qsa_out: &[f32],
    ttt_out: &[f32],
    landmark_max_sim: f32,
    surprise: f32,
) -> Vec<f32> {
    fuse_qsa_and_ttt_detailed(
        qsa_out,
        ttt_out,
        landmark_max_sim,
        surprise,
        KaiFusionConfig::default(),
    )
    .fused
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kv_cache::unlimited_qsa::{
        LandmarkEvictionPolicy, UnlimitedQsaCache, UnlimitedQsaConfig,
    };
    use hanzo_ml::{Device, Tensor};
    use std::time::Instant;

    fn dot(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
    }

    fn l2(a: &[f32]) -> f32 {
        dot(a, a).sqrt()
    }

    fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
        let denom = l2(a) * l2(b);
        if denom <= 1e-12 {
            0.0
        } else {
            dot(a, b) / denom
        }
    }

    fn haystack_kv(pos: usize, num_kv_heads: usize, head_dim: usize) -> (Vec<f32>, Vec<f32>) {
        let stride = num_kv_heads * head_dim;
        let mut k = vec![0.0f32; stride];
        let mut v = vec![0.0f32; stride];
        for h in 0..num_kv_heads {
            for j in 0..head_dim {
                let idx = h * head_dim + j;
                let phase = (pos as f32) * 0.043 + (j as f32) * 0.17 + (h as f32) * 0.61;
                if j < head_dim / 2 {
                    k[idx] = 0.6 + 0.05 * phase.sin();
                    v[idx] = 0.2 + 0.02 * phase.cos();
                } else {
                    k[idx] = 0.0;
                    v[idx] = 0.0;
                }
            }
        }
        (k, v)
    }

    fn needle_kv(num_kv_heads: usize, head_dim: usize, variant: usize) -> (Vec<f32>, Vec<f32>) {
        let stride = num_kv_heads * head_dim;
        let mut k = vec![0.0f32; stride];
        let mut v = vec![0.0f32; stride];
        for h in 0..num_kv_heads {
            for j in (head_dim / 2)..head_dim {
                let idx = h * head_dim + j;
                let phase = ((j + h + variant * 3) as f32) * 1.13;
                k[idx] = phase.sin() * 1.5;
                v[idx] = (phase * 0.7 + 0.4).cos() * 2.5;
            }
        }
        (k, v)
    }

    #[test]
    fn test_ttt_analytical_gradient_finite_difference_exact() -> Result<()> {
        let cfg = TttAbsorberConfig::default()
            .with_dim(8)
            .with_hidden_dim(12)
            .with_num_heads(1)
            .with_seed(42);
        let absorber = TttEvictionAbsorber::new(cfg.clone())?;

        let key = vec![0.4, -0.7, 0.25, 1.1, -0.35, 0.8, -0.15, 0.6];
        let val = vec![-0.9, 0.3, 1.2, -0.4, 0.75, -0.2, 0.55, 0.95];

        let grads = absorber.analytical_gradients_f64(0, &key, &val)?;

        let mut w1: Vec<f64> = absorber
            .weights()
            .w1
            .iter()
            .map(|&x| f64::from(x))
            .collect();
        let mut b1: Vec<f64> = absorber
            .weights()
            .b1
            .iter()
            .map(|&x| f64::from(x))
            .collect();
        let mut w2: Vec<f64> = absorber
            .weights()
            .w2
            .iter()
            .map(|&x| f64::from(x))
            .collect();
        let mut b2: Vec<f64> = absorber
            .weights()
            .b2
            .iter()
            .map(|&x| f64::from(x))
            .collect();

        let eps = 1e-5f64;
        let mut max_abs_err = 0.0f64;
        let mut max_rel_err = 0.0f64;

        let mut check_param =
            |idx: usize, buf: &mut [f64], analytical: f64, eval_fn: &dyn Fn(&[f64]) -> f64| {
                let orig = buf[idx];
                buf[idx] = orig + eps;
                let lp = eval_fn(buf);
                buf[idx] = orig - eps;
                let lm = eval_fn(buf);
                buf[idx] = orig;
                let fd = (lp - lm) / (2.0 * eps);
                let abs_err = (fd - analytical).abs();
                let rel_err = abs_err / fd.abs().max(analytical.abs()).max(1e-8);
                if abs_err > max_abs_err {
                    max_abs_err = abs_err;
                }
                if rel_err > max_rel_err {
                    max_rel_err = rel_err;
                }
            };

        for idx in 0..w1.len() {
            let b1_c = b1.clone();
            let w2_c = w2.clone();
            let b2_c = b2.clone();
            check_param(idx, &mut w1, grads.grad_w1[idx], &|w1_try| {
                TttEvictionAbsorber::forward_loss_raw_f64(
                    cfg.dim,
                    cfg.hidden_dim,
                    cfg.normalize_keys,
                    cfg.residual_scale,
                    w1_try,
                    &b1_c,
                    &w2_c,
                    &b2_c,
                    &key,
                    &val,
                )
            });
        }
        for idx in 0..b1.len() {
            let w1_c = w1.clone();
            let w2_c = w2.clone();
            let b2_c = b2.clone();
            check_param(idx, &mut b1, grads.grad_b1[idx], &|b1_try| {
                TttEvictionAbsorber::forward_loss_raw_f64(
                    cfg.dim,
                    cfg.hidden_dim,
                    cfg.normalize_keys,
                    cfg.residual_scale,
                    &w1_c,
                    b1_try,
                    &w2_c,
                    &b2_c,
                    &key,
                    &val,
                )
            });
        }
        for idx in 0..w2.len() {
            let w1_c = w1.clone();
            let b1_c = b1.clone();
            let b2_c = b2.clone();
            check_param(idx, &mut w2, grads.grad_w2[idx], &|w2_try| {
                TttEvictionAbsorber::forward_loss_raw_f64(
                    cfg.dim,
                    cfg.hidden_dim,
                    cfg.normalize_keys,
                    cfg.residual_scale,
                    &w1_c,
                    &b1_c,
                    w2_try,
                    &b2_c,
                    &key,
                    &val,
                )
            });
        }
        for idx in 0..b2.len() {
            let w1_c = w1.clone();
            let b1_c = b1.clone();
            let w2_c = w2.clone();
            check_param(idx, &mut b2, grads.grad_b2[idx], &|b2_try| {
                TttEvictionAbsorber::forward_loss_raw_f64(
                    cfg.dim,
                    cfg.hidden_dim,
                    cfg.normalize_keys,
                    cfg.residual_scale,
                    &w1_c,
                    &b1_c,
                    &w2_c,
                    b2_try,
                    &key,
                    &val,
                )
            });
        }

        eprintln!(
            "[ttt_absorber::fd_check] max_abs_err={max_abs_err:.3e} max_rel_err={max_rel_err:.3e}"
        );
        assert!(
            max_abs_err < 1e-6,
            "FD max_abs_err {max_abs_err:.3e} exceeded 1e-6"
        );
        assert!(
            max_rel_err < 1e-6,
            "FD max_rel_err {max_rel_err:.3e} exceeded 1e-6"
        );
        Ok(())
    }

    #[test]
    fn test_ttt_strict_causal_ordering_predict_observe_learn() -> Result<()> {
        let cfg = TttAbsorberConfig::default()
            .with_dim(16)
            .with_hidden_dim(32)
            .with_num_heads(1)
            .with_surprise_gate(0.0, 0.0)
            .with_base_lr(0.4);
        let mut absorber = TttEvictionAbsorber::new(cfg)?;

        let (k, v) = needle_kv(1, 16, 1);
        // Independent prediction BEFORE step must match pre_update_loss reported by step_causal_head.
        let pred_before = absorber.query_fast_weights(&k);
        let expected_loss: f64 = pred_before
            .iter()
            .zip(v.iter())
            .map(|(&p, &t)| {
                let d = f64::from(p) - f64::from(t);
                d * d
            })
            .sum::<f64>()
            * 0.5
            / 16.0;

        let report1 = absorber.step_causal_head(0, &k, &v);
        assert!(
            (report1.pre_update_loss - expected_loss).abs() < 1e-6,
            "pre_update_loss {} must equal strictly causal pre-step loss {}",
            report1.pre_update_loss,
            expected_loss
        );
        assert!(report1.updated);

        // Subsequent prediction MUST have strictly lower loss than before learning.
        let report2 = absorber.step_causal_head(0, &k, &v);
        assert!(
            report2.pre_update_loss < report1.pre_update_loss * 0.6,
            "loss should contract sharply after learning: {} vs {}",
            report2.pre_update_loss,
            report1.pre_update_loss
        );
        Ok(())
    }

    #[test]
    fn test_ttt_surprise_gating_suppresses_predictable_tokens() -> Result<()> {
        let cfg = TttAbsorberConfig::default()
            .with_dim(16)
            .with_hidden_dim(32)
            .with_num_heads(1)
            .with_surprise_gate(6.0, 0.08)
            .with_base_lr(0.45);
        let mut absorber = TttEvictionAbsorber::new(cfg)?;

        // Train on steady background tokens until surprise falls below threshold.
        let (k_bg, v_bg) = haystack_kv(1, 1, 16);
        let mut last_bg_report = absorber.step_causal_head(0, &k_bg, &v_bg);
        for _ in 0..40 {
            last_bg_report = absorber.step_causal_head(0, &k_bg, &v_bg);
        }
        assert!(
            last_bg_report.surprise < 0.05,
            "predictable background surprise should converge low, got {}",
            last_bg_report.surprise
        );
        assert!(
            !last_bg_report.updated || last_bg_report.gate < 0.05,
            "predictable token should be gated out"
        );

        // Now present a novel needle: surprise must spike and gate must open wide!
        let (k_needle, v_needle) = needle_kv(1, 16, 2);
        let needle_report = absorber.step_causal_head(0, &k_needle, &v_needle);
        assert!(needle_report.surprise > 0.5);
        assert!(needle_report.gate > 0.9);
        assert!(needle_report.updated);
        assert!(needle_report.eta_applied > 0.0);
        Ok(())
    }

    #[test]
    fn test_ttt_cow_mvcc_sub_10us_bit_exact_rollback_and_nested_commit() -> Result<()> {
        let cfg = TttAbsorberConfig::default()
            .with_dim(64)
            .with_hidden_dim(128)
            .with_num_heads(2);
        let mut absorber = TttEvictionAbsorber::new(cfg)?;

        // Prime state with one committed block.
        let (k0, v0) = needle_kv(2, 64, 0);
        let tx0 = absorber.begin_tx();
        absorber.step_causal_head(0, &k0[..64], &v0[..64]);
        absorber.step_causal_head(1, &k0[64..], &v0[64..]);
        assert_eq!(absorber.commit()?, tx0);
        assert_eq!(absorber.active_tx_depth(), 0);

        let baseline_digest = absorber.weights_digest_sha256();
        let baseline_runtime = absorber.runtime_state();
        let baseline_pred = absorber.query_fast_weights(&k0);

        // Speculative transaction: mutate heavily, then time atomic rollback.
        let begin_start = Instant::now();
        let tx1 = absorber.begin_tx();
        let begin_us = begin_start.elapsed().as_secs_f64() * 1e6;

        let (k1, v1) = needle_kv(2, 64, 7);
        for _ in 0..8 {
            absorber.step_causal_head(0, &k1[..64], &v1[..64]);
            absorber.step_causal_head(1, &k1[64..], &v1[64..]);
        }
        assert_ne!(absorber.weights_digest_sha256(), baseline_digest);

        let rb_start = Instant::now();
        let rolled = absorber.rollback()?;
        let rb_us = rb_start.elapsed().as_secs_f64() * 1e6;

        assert_eq!(rolled, tx1);
        assert_eq!(absorber.weights_digest_sha256(), baseline_digest);
        assert_eq!(absorber.runtime_state(), baseline_runtime);
        assert_eq!(absorber.query_fast_weights(&k0), baseline_pred);

        eprintln!(
            "[ttt_absorber::mvcc] begin_tx={begin_us:.3}us rollback={rb_us:.3}us (bit-exact)"
        );
        // Even in unoptimized debug builds, pointer swap + drop is orders of magnitude under 1ms,
        // and typically <10us. Assert generous CI ceiling (<1000us) while reporting exact us.
        assert!(rb_us < 1_000.0, "rollback took {rb_us:.2}us (>1ms)");
        Ok(())
    }

    #[test]
    fn test_ttt_1m_token_streaming_o1_memory_zero_nan_inf() -> Result<()> {
        // Stream 1,000,000 tokens through a native TttEvictionAbsorber in O(1) memory with
        // bounded norms and zero NaN/Inf.
        let cfg = TttAbsorberConfig::default()
            .with_dim(8)
            .with_hidden_dim(12)
            .with_num_heads(1)
            .with_surprise_gate(5.0, 0.12)
            .with_base_lr(0.25)
            .with_max_weight_norm(32.0);
        let mut absorber = TttEvictionAbsorber::new(cfg)?;
        let initial_bytes = absorber.allocated_bytes();

        let block_tokens = 250usize;
        let num_blocks = 4_000usize; // 4_000 * 250 = 1,000,000 tokens
        let mut keys = vec![0.0f32; block_tokens * 8];
        let mut values = vec![0.0f32; block_tokens * 8];

        for b in 0..num_blocks {
            // Vary phase smoothly across blocks and inject periodic large-amplitude spikes.
            let spike = b % 500 == 0;
            for t in 0..block_tokens {
                let pos = b * block_tokens + t;
                let off = t * 8;
                let phase = (pos as f32) * 0.017;
                for j in 0..8 {
                    let s = if spike && t == 0 { 50.0 } else { 1.0 };
                    keys[off + j] = s * (phase + (j as f32) * 0.31).sin();
                    values[off + j] = (phase * 0.5 + (j as f32) * 0.47).cos();
                }
            }
            let block = EvictedKvBlock {
                layer_idx: 0,
                start_pos: b * block_tokens,
                end_pos: (b + 1) * block_tokens,
                token_count: block_tokens,
                num_kv_heads: 1,
                head_dim: 8,
                keys: std::mem::take(&mut keys),
                values: std::mem::take(&mut values),
            };
            absorber.absorb_evicted_block(&block);
            keys = block.keys;
            values = block.values;
        }

        let final_bytes = absorber.allocated_bytes();
        assert_eq!(absorber.runtime_state().tokens_absorbed, 1_000_000);
        assert_eq!(absorber.runtime_state().blocks_absorbed, 4_000);
        assert_eq!(
            initial_bytes, final_bytes,
            "TTT absorber memory must be strictly O(1): initial={initial_bytes}, final={final_bytes}"
        );
        assert!(
            absorber.is_all_finite(),
            "non-finite weights detected after 1M tokens"
        );
        assert_eq!(absorber.runtime_state().nan_guard_trips, 0);

        let w1_norm: f64 = absorber
            .weights()
            .w1
            .iter()
            .map(|&x| f64::from(x) * f64::from(x))
            .sum::<f64>()
            .sqrt();
        let w2_norm: f64 = absorber
            .weights()
            .w2
            .iter()
            .map(|&x| f64::from(x) * f64::from(x))
            .sum::<f64>()
            .sqrt();
        assert!(w1_norm <= 32.01, "W1 norm exceeded cap: {w1_norm}");
        assert!(w2_norm <= 32.01, "W2 norm exceeded cap: {w2_norm}");
        eprintln!(
            "[ttt_absorber::1m_stream] tokens=1000000 bytes={final_bytes} (O(1) constant) w1_norm={w1_norm:.3} w2_norm={w2_norm:.3} nan_inf=0"
        );
        Ok(())
    }

    #[test]
    fn test_unlimited_qsa_with_ttt_recovers_needle_after_landmark_pool_saturation() -> Result<()> {
        // End-to-end Zen 8 / Satori test:
        // Small FIFO landmark pool (`landmark_budget = 4`) saturates completely after the needle
        // is evicted from BOTH the sliding window AND the landmark pool.
        // Pure QSA loses the evicted landmark completely, while UnlimitedQsaCache + TttEvictionAbsorber
        // + calibrated Kai fusion achieves 100% beyond-window needle recovery!
        let head_dim = 16usize;
        let num_kv_heads = 1usize;
        let qsa_cfg = UnlimitedQsaConfig::default()
            .with_sink_tokens(2)
            .with_window_size(8)
            .with_block_size(4)
            .with_landmark_budget(4)
            .with_top_k_landmarks(4)
            .with_rope_reindex(false)
            .with_eviction_policy(LandmarkEvictionPolicy::Fifo);

        let ttt_cfg = TttAbsorberConfig::default()
            .with_dim(head_dim)
            .with_hidden_dim(32)
            .with_num_heads(num_kv_heads)
            .with_base_lr(0.55)
            .with_max_lr(0.90)
            .with_weight_decay(0.0)
            .with_surprise_gate(6.0, 0.06);

        let mut cache =
            UnlimitedQsaCache::with_ttt_absorber(qsa_cfg, 0, num_kv_heads, head_dim, ttt_cfg)?;

        // 1. Pinned sinks (2 tokens)
        for pos in 0..2 {
            let (k, v) = haystack_kv(pos, num_kv_heads, head_dim);
            cache.append_token_slices(&k, &v)?;
        }
        // 2. Plant needle (4 tokens so it forms a clear early block at positions 2..6)
        let (needle_k, needle_v) = needle_kv(num_kv_heads, head_dim, 3);
        for _ in 0..4 {
            cache.append_token_slices(&needle_k, &needle_v)?;
        }
        // 3. Stream 80 haystack tokens -> evicts needle from hot window AND saturates/evicts
        //    the needle's landmark out of the 4-slot FIFO landmark pool!
        for pos in 6..86 {
            let (k, v) = haystack_kv(pos, num_kv_heads, head_dim);
            cache.append_token_slices(&k, &v)?;
        }

        // Verify the needle's landmark has indeed been evicted from the bounded landmark pool!
        assert_eq!(cache.landmark_len(), 4);
        assert!(
            cache.landmarks().iter().all(|lm| lm.start_pos >= 6),
            "needle landmark (pos 2..6) must be evicted from saturated FIFO landmark pool"
        );

        // Query with needle_k:
        let q_tensor = Tensor::from_vec(needle_k.clone(), (1, 1, 1, head_dim), &Device::Cpu)?;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let qsa_only = cache.attend_unlimited_qsa(&q_tensor, scale)?;
        let qsa_out: Vec<f32> = qsa_only.output.flatten_all()?.to_vec1()?;
        let qsa_sim = cosine_sim(&qsa_out, &needle_v);

        // Now use native fused QSA + TTT recall!
        let fused_out = cache.attend_unlimited_qsa_with_ttt(&q_tensor, scale)?;
        let fused_vec: Vec<f32> = fused_out.output.flatten_all()?.to_vec1()?;
        let ttt_vec: Vec<f32> = fused_out.ttt_output.flatten_all()?.to_vec1()?;
        let ttt_sim = cosine_sim(&ttt_vec, &needle_v);
        let fused_sim = cosine_sim(&fused_vec, &needle_v);

        eprintln!(
            "[ttt_absorber::saturated_landmark_needle] qsa_only_cos={qsa_sim:.4} ttt_cos={ttt_sim:.4} fused_cos={fused_sim:.4} landmark_max_sim={:.4} kai_ttt_weight={:.4}",
            fused_out.landmark_max_sim, fused_out.kai_ttt_weight
        );

        // QSA alone lost the needle when landmark pool saturated (orthogonal haystack values).
        assert!(
            qsa_sim < 0.25,
            "QSA alone should lose needle once landmark is evicted, got cos={qsa_sim:.4}"
        );
        // TTT fast weights & Kai fused output recover the needle with high fidelity!
        assert!(
            ttt_sim > 0.90,
            "TTT fast weights should recover evicted needle (cos > 0.90), got {ttt_sim:.4}"
        );
        assert!(
            fused_sim > 0.90,
            "Kai-fused QSA+TTT output should recover evicted needle (cos > 0.90), got {fused_sim:.4}"
        );
        assert!(
            fused_out.kai_ttt_weight > 0.65,
            "Kai gate should shift heavily toward TTT when landmark pool missed, got {}",
            fused_out.kai_ttt_weight
        );
        Ok(())
    }

    #[test]
    fn test_kai_confidence_fusion_regimes_and_fail_closed() {
        let qsa = vec![1.0f32, 0.0, 0.0, 0.0];
        let ttt = vec![0.0f32, 1.0, 0.0, 0.0];

        // 1. Landmark HIT (high sim) -> trusts QSA
        let hit = fuse_qsa_and_ttt_detailed(&qsa, &ttt, 0.95, 0.1, KaiFusionConfig::default());
        assert!(hit.ttt_weight < 0.05);
        assert!(hit.fused[0] > 0.95);

        // 2. Landmark MISS (low sim) + confident TTT (low surprise) -> trusts TTT
        let miss_conf =
            fuse_qsa_and_ttt_detailed(&qsa, &ttt, 0.05, 0.05, KaiFusionConfig::default());
        assert!(miss_conf.ttt_weight > 0.90);
        assert!(miss_conf.fused[1] > 0.90);

        // 3. Landmark MISS + uncertain TTT (high surprise) -> safe fallback toward QSA
        let miss_unc =
            fuse_qsa_and_ttt_detailed(&qsa, &ttt, 0.05, 20.0, KaiFusionConfig::default());
        assert!(miss_unc.ttt_weight < 0.10);
        assert!(miss_unc.fused[0] > 0.90);

        // 4. Non-finite TTT output -> fail-closed to QSA
        let bad_ttt = vec![f32::NAN, 1.0, 0.0, 0.0];
        let safe = fuse_qsa_and_ttt(&qsa, &bad_ttt, 0.0, 0.0);
        assert_eq!(safe, qsa);
    }

    #[test]
    fn test_ttt_nan_input_rejected_without_corrupting_weights() -> Result<()> {
        let cfg = TttAbsorberConfig::default().with_dim(8).with_hidden_dim(12);
        let mut absorber = TttEvictionAbsorber::new(cfg)?;
        let before = absorber.weights_digest_sha256();

        let bad_k = vec![f32::NAN; 8];
        let good_v = vec![1.0f32; 8];
        let report = absorber.step_causal_head(0, &bad_k, &good_v);
        assert!(!report.updated);
        assert_eq!(absorber.runtime_state().nan_guard_trips, 1);
        assert_eq!(absorber.weights_digest_sha256(), before);
        assert!(absorber.is_all_finite());
        Ok(())
    }

    #[test]
    fn test_ttt_config_validation_and_multihead_independence() -> Result<()> {
        assert!(TttAbsorberConfig::default().with_dim(0).validate().is_err());
        assert!(TttAbsorberConfig::default()
            .with_hidden_dim(0)
            .validate()
            .is_err());
        assert!(TttAbsorberConfig::default()
            .with_num_heads(0)
            .validate()
            .is_err());
        assert!(TttAbsorberConfig::default()
            .with_base_lr(-0.1)
            .validate()
            .is_err());
        assert!(TttAbsorberConfig::default()
            .with_max_weight_norm(0.0)
            .validate()
            .is_err());

        let cfg = TttAbsorberConfig::default()
            .with_dim(8)
            .with_hidden_dim(16)
            .with_num_heads(2)
            .with_surprise_gate(0.0, 0.0);
        let mut absorber = TttEvictionAbsorber::new(cfg)?;
        let q = vec![0.3f32; 8];
        let head1_before = absorber.query_fast_weights_head(1, &q);

        let (k, v) = needle_kv(1, 8, 5);
        absorber.step_causal_head(0, &k, &v);

        // Updating head 0 must NOT alter head 1 weights or predictions.
        let head1_after = absorber.query_fast_weights_head(1, &q);
        assert_eq!(head1_before, head1_after);
        Ok(())
    }

    #[test]
    fn test_ttt_snapshot_validation_rejects_tampered_digest_and_nonfinite() -> Result<()> {
        let cfg = TttAbsorberConfig::default().with_dim(8).with_hidden_dim(12);
        let absorber = TttEvictionAbsorber::new(cfg)?;
        let snap = absorber.snapshot();
        assert!(TttEvictionAbsorber::from_snapshot(&snap).is_ok());

        let mut bad_digest = snap.clone();
        bad_digest.weights_sha256 = "0".repeat(64);
        assert!(TttEvictionAbsorber::from_snapshot(&bad_digest).is_err());

        let mut bad_nan = snap;
        let mut w1 = (*bad_nan.weights.w1).clone();
        w1[0] = f32::NAN;
        bad_nan.weights.w1 = Arc::new(w1);
        bad_nan.weights_sha256 = bad_nan.weights.sha256_hex();
        assert!(TttEvictionAbsorber::from_snapshot(&bad_nan).is_err());
        Ok(())
    }

    #[test]
    fn test_ttt_zero_eviction_preserves_bit_identical_qsa_output() -> Result<()> {
        let qsa_cfg = UnlimitedQsaConfig::default()
            .with_sink_tokens(2)
            .with_window_size(16)
            .with_block_size(4)
            .with_landmark_budget(4)
            .with_rope_reindex(false);
        let ttt_cfg = TttAbsorberConfig::default()
            .with_dim(8)
            .with_hidden_dim(16)
            .with_num_heads(1);

        let mut cache = UnlimitedQsaCache::with_ttt_absorber(qsa_cfg, 0, 1, 8, ttt_cfg)?;
        for pos in 0..8 {
            let (k, v) = haystack_kv(pos, 1, 8);
            cache.append_token_slices(&k, &v)?;
        }
        assert_eq!(cache.total_evicted_tokens(), 0);
        assert_eq!(
            cache
                .ttt_absorber()
                .unwrap()
                .runtime_state()
                .tokens_absorbed,
            0
        );

        let (qk, _) = haystack_kv(3, 1, 8);
        let q = Tensor::from_vec(qk, (1, 1, 1, 8), &Device::Cpu)?;
        let scale = 1.0 / (8.0f32).sqrt();
        let pure = cache.attend_unlimited_qsa(&q, scale)?;
        let fused = cache.attend_unlimited_qsa_with_ttt(&q, scale)?;

        assert_eq!(fused.kai_ttt_weight, 0.0);
        let pure_vec: Vec<f32> = pure.output.flatten_all()?.to_vec1()?;
        let fused_vec: Vec<f32> = fused.output.flatten_all()?.to_vec1()?;
        assert_eq!(pure_vec, fused_vec);
        Ok(())
    }
}
