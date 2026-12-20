//! Zen 8 Query-Conditioned Kai-Gated Eviction-to-TTT-MLP Fast-Weight Absorption
//! + `zen8_satori_v1_overlay.safetensors` Sidecar Loader.
//!
//! Pairs natively with [`super::qsa_sliding`] (Unlimited QSA Sliding Window) to give Zen 7 / Zen 8
//! eager hybrid QSA attention **both** strictly O(1) bounded KV memory AND persistent parametric
//! fast-weight recall of structured information evicted past the sliding window boundary:
//!
//! 1. **Exact Step-0 Zen 7 Identity**: `gamma_ttt` is zero-initialized (`0.0`), so
//!    `gamma_ttt(q) = sigmoid(gate(q, ||y_ttt||)) * max_gate * tanh(gamma_ttt)` evaluates to
//!    exact `0.0` (`max_abs_diff == 0.0`) before any overlay training or gate activation.
//! 2. **Unsupervised 2-Stage Kai Epistemic Eviction Gate**:
//!    - Stage 1 (Predictive Surprise Short-Circuit): computes pre-update TTT prediction RMS on
//!      unit-normalized causal targets; short-circuits immediately when `< kai_surprise_floor`
//!      with zero fast-weight mutation.
//!    - Stage 2 (Cross-Half Epistemic Generalization Probe): splits the evicted causal pairs into
//!      Half 1 and Half 2, executes a virtual 1-step sparse NLMS update on Half 1 (never mutating
//!      live fast weights), and measures relative MSE reduction on Half 2:
//!      `Delta_gen = (MSE_before - MSE_after) / (MSE_before + 1e-6)`.
//!      Structured learnable chunks generalize (`Delta_gen >= kai_tau_gen`) and are absorbed;
//!      unstructured aleatoric noise fails to generalize (`Delta_gen < kai_tau_gen`) and is
//!      rejected with **zero** fast-weight mutation (`delta_l2 == 0.0`).
//! 3. **Sparse Key-Selective NLMS TTT-MLP**: uses overflow-safe smooth sparse activation
//!    `softplus(beta * z) / beta` (`beta = 6.0`) with negative sparsity margin `b1 = -1.15`,
//!    normalized LMS step scaling `1 / (||h||^2 + 0.5)`, and zero-anchored output bias `b2 = 0`
//!    to minimize cross-key interference across arbitrarily long streams.
//! 4. **Per-Sequence Transactional Fast State**: each sequence holds its own O(1) `(w1, b1, w2, b2)`
//!    fast weights with bit-exact [`Zen8TttLayerState::snapshot`] / [`Zen8TttLayerState::rollback`]
//!    (`max_abs_diff == 0.0`) and [`Zen8TttLayerState::reset`].
//! 5. **Dual-Schema Sidecar Loader**: [`Zen8TttOverlay::from_safetensors`] natively loads both
//!    `model.layers.{L}.zen8_ttt.*` and `zen8_satori.layers.{L}.ttt_*` (`zen8_satori_v1_overlay.safetensors`)
//!    manifests while rejecting any forbidden LoRA keys.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::{OnceLock, RwLock};

use hanzo_ml::{DType, Device, Result, Tensor, D};
use serde::{Deserialize, Serialize};

use super::qsa_sliding::QsaEvictionReport;

/// Primary env var enabling Zen 8 Kai-Gated Eviction-to-TTT-MLP (opt-in; default OFF).
pub const ENV_ZEN8_TTT_EVICTION: &str = "HANZO_ZEN8_TTT_EVICTION";
pub const ENV_ENGINE_ZEN8_TTT_EVICTION: &str = "ENGINE_ZEN8_TTT_EVICTION";

/// Env var specifying a `zen8_satori_v1_overlay.safetensors` sidecar path (implies enabled).
pub const ENV_ZEN8_OVERLAY: &str = "HANZO_ZEN8_OVERLAY";
pub const ENV_ENGINE_ZEN8_OVERLAY: &str = "ENGINE_ZEN8_OVERLAY";

/// Optional env overrides for TTT-MLP dimensions and Kai gate thresholds.
pub const ENV_ZEN8_TTT_FF_DIM: &str = "HANZO_ZEN8_TTT_FF_DIM";
pub const ENV_ZEN8_KAI_TAU_GEN: &str = "HANZO_ZEN8_KAI_TAU_GEN";
pub const ENV_ZEN8_KAI_SURPRISE_FLOOR: &str = "HANZO_ZEN8_KAI_SURPRISE_FLOOR";
pub const ENV_ZEN8_INNER_LR: &str = "HANZO_ZEN8_INNER_LR";
pub const ENV_ZEN8_MAX_GATE: &str = "HANZO_ZEN8_MAX_GATE";

pub const DEFAULT_ZEN8_NUM_HEADS: usize = 8;
pub const DEFAULT_ZEN8_HEAD_DIM: usize = 128;
pub const DEFAULT_ZEN8_MEM_FF_DIM: usize = 128;
pub const DEFAULT_ZEN8_KAI_TAU_GEN: f32 = 0.25;
pub const DEFAULT_ZEN8_KAI_SURPRISE_FLOOR: f32 = 0.05;
pub const DEFAULT_ZEN8_INNER_LR: f32 = 0.8;
pub const DEFAULT_ZEN8_INNER_STEPS: usize = 4;
pub const DEFAULT_ZEN8_EVICT_CHUNK_TOKENS: usize = 8;
pub const DEFAULT_ZEN8_SPARSE_BETA: f32 = 6.0;
pub const DEFAULT_ZEN8_MAX_GATE: f32 = 3.5;

fn default_num_heads() -> usize {
    DEFAULT_ZEN8_NUM_HEADS
}

fn default_mem_head_dim() -> usize {
    DEFAULT_ZEN8_HEAD_DIM
}

fn default_mem_ff_dim() -> usize {
    DEFAULT_ZEN8_MEM_FF_DIM
}

fn default_kai_tau_gen() -> f32 {
    DEFAULT_ZEN8_KAI_TAU_GEN
}

fn default_kai_surprise_floor() -> f32 {
    DEFAULT_ZEN8_KAI_SURPRISE_FLOOR
}

fn default_inner_lr() -> f32 {
    DEFAULT_ZEN8_INNER_LR
}

fn default_inner_steps() -> usize {
    DEFAULT_ZEN8_INNER_STEPS
}

fn default_evict_chunk_tokens() -> usize {
    DEFAULT_ZEN8_EVICT_CHUNK_TOKENS
}

fn default_sparse_beta() -> f32 {
    DEFAULT_ZEN8_SPARSE_BETA
}

fn default_max_gate() -> f32 {
    DEFAULT_ZEN8_MAX_GATE
}

/// Configuration for Zen 8 Kai-Gated Eviction-to-TTT-MLP Fast-Weight Absorption (opt-in; default OFF).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Zen8TttConfig {
    /// Master enable switch (default `false` -> zero overhead / zero regressions when OFF).
    #[serde(default)]
    pub enabled: bool,
    /// Number of TTT-MLP fast-weight heads (default `8`; overridden by overlay safetensors if loaded).
    #[serde(default = "default_num_heads")]
    pub num_heads: usize,
    /// Per-head fast-weight key/value projection width (default `128`; overridden by overlay).
    #[serde(default = "default_mem_head_dim")]
    pub mem_head_dim: usize,
    /// Sparse TTT-MLP hidden width per head (default `128`; overridden by overlay safetensors).
    #[serde(default = "default_mem_ff_dim")]
    pub mem_ff_dim: usize,
    /// Unsupervised Kai cross-half epistemic generalization threshold `Delta_gen` (default `0.25`).
    #[serde(default = "default_kai_tau_gen")]
    pub kai_tau_gen: f32,
    /// Predictive surprise RMS floor below which low-surprise chunks short-circuit (default `0.05`).
    #[serde(default = "default_kai_surprise_floor")]
    pub kai_surprise_floor: f32,
    /// Normalized LMS inner learning rate for accepted eviction chunks (default `0.8`).
    #[serde(default = "default_inner_lr")]
    pub inner_lr: f32,
    /// Number of sparse NLMS inner gradient steps per accepted eviction chunk (default `4`).
    #[serde(default = "default_inner_steps")]
    pub inner_steps: usize,
    /// Minimum accumulated unpromoted evicted tokens per Kai consolidation chunk (default `8`, >= 4).
    #[serde(default = "default_evict_chunk_tokens")]
    pub evict_chunk_tokens: usize,
    /// Smooth sparse softplus sharpness `beta` (`softplus(beta * z) / beta`, default `6.0`).
    #[serde(default = "default_sparse_beta")]
    pub sparse_beta: f32,
    /// Maximum query-conditioned readout gate scale multiplying `tanh(gamma_ttt)` (default `3.5`).
    #[serde(default = "default_max_gate")]
    pub max_gate: f32,
    /// Optional path to a `zen8_satori_v1_overlay.safetensors` sidecar checkpoint.
    #[serde(default)]
    pub overlay_path: Option<PathBuf>,
}

impl Default for Zen8TttConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            num_heads: DEFAULT_ZEN8_NUM_HEADS,
            mem_head_dim: DEFAULT_ZEN8_HEAD_DIM,
            mem_ff_dim: DEFAULT_ZEN8_MEM_FF_DIM,
            kai_tau_gen: DEFAULT_ZEN8_KAI_TAU_GEN,
            kai_surprise_floor: DEFAULT_ZEN8_KAI_SURPRISE_FLOOR,
            inner_lr: DEFAULT_ZEN8_INNER_LR,
            inner_steps: DEFAULT_ZEN8_INNER_STEPS,
            evict_chunk_tokens: DEFAULT_ZEN8_EVICT_CHUNK_TOKENS,
            sparse_beta: DEFAULT_ZEN8_SPARSE_BETA,
            max_gate: DEFAULT_ZEN8_MAX_GATE,
            overlay_path: None,
        }
    }
}

fn global_zen8_ttt_slot() -> &'static RwLock<Option<Zen8TttConfig>> {
    static GLOBAL_ZEN8_TTT: OnceLock<RwLock<Option<Zen8TttConfig>>> = OnceLock::new();
    GLOBAL_ZEN8_TTT.get_or_init(|| RwLock::new(Zen8TttConfig::from_env()))
}

#[cfg(test)]
thread_local! {
    static THREAD_LOCAL_ZEN8_TTT: std::cell::RefCell<Option<Option<Zen8TttConfig>>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
pub(crate) struct ScopedZen8TttOverride {
    prev: Option<Option<Zen8TttConfig>>,
}

#[cfg(test)]
impl Drop for ScopedZen8TttOverride {
    fn drop(&mut self) {
        THREAD_LOCAL_ZEN8_TTT.with(|cell| {
            let _ = cell.replace(self.prev.take());
        });
    }
}

impl Zen8TttConfig {
    /// Enabled Zen 8 Eviction-to-TTT-MLP preset (`mem_ff_dim = 128`, `kai_tau_gen = 0.25`,
    /// `kai_surprise_floor = 0.05`, `inner_lr = 0.8`, `max_gate = 3.5`).
    pub fn zen8() -> Self {
        Self {
            enabled: true,
            ..Self::default()
        }
    }

    pub fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    pub fn with_num_heads(mut self, num_heads: usize) -> Self {
        self.num_heads = num_heads;
        self
    }

    pub fn with_mem_head_dim(mut self, mem_head_dim: usize) -> Self {
        self.mem_head_dim = mem_head_dim;
        self
    }

    pub fn with_mem_ff_dim(mut self, mem_ff_dim: usize) -> Self {
        self.mem_ff_dim = mem_ff_dim;
        self
    }

    pub fn with_kai_tau_gen(mut self, kai_tau_gen: f32) -> Self {
        self.kai_tau_gen = kai_tau_gen;
        self
    }

    pub fn with_kai_surprise_floor(mut self, kai_surprise_floor: f32) -> Self {
        self.kai_surprise_floor = kai_surprise_floor;
        self
    }

    pub fn with_inner_lr(mut self, inner_lr: f32) -> Self {
        self.inner_lr = inner_lr;
        self
    }

    pub fn with_inner_steps(mut self, inner_steps: usize) -> Self {
        self.inner_steps = inner_steps;
        self
    }

    pub fn with_evict_chunk_tokens(mut self, evict_chunk_tokens: usize) -> Self {
        self.evict_chunk_tokens = evict_chunk_tokens;
        self
    }

    pub fn with_max_gate(mut self, max_gate: f32) -> Self {
        self.max_gate = max_gate;
        self
    }

    pub fn with_overlay_path(mut self, overlay_path: Option<PathBuf>) -> Self {
        if overlay_path.is_some() {
            self.enabled = true;
        }
        self.overlay_path = overlay_path;
        self
    }

    /// Validate configuration invariants.
    pub fn validate(&self) -> Result<()> {
        if self.num_heads == 0 || self.mem_head_dim == 0 || self.mem_ff_dim == 0 {
            hanzo_ml::bail!(
                "Zen8TttConfig: num_heads ({}), mem_head_dim ({}), and mem_ff_dim ({}) must be > 0",
                self.num_heads,
                self.mem_head_dim,
                self.mem_ff_dim
            );
        }
        if !self.kai_tau_gen.is_finite() || self.kai_tau_gen < -1.0 || self.kai_tau_gen > 1.0 {
            hanzo_ml::bail!(
                "Zen8TttConfig: kai_tau_gen ({}) must be finite and in [-1.0, 1.0]",
                self.kai_tau_gen
            );
        }
        if !self.kai_surprise_floor.is_finite() || self.kai_surprise_floor < 0.0 {
            hanzo_ml::bail!(
                "Zen8TttConfig: kai_surprise_floor ({}) must be finite and >= 0.0",
                self.kai_surprise_floor
            );
        }
        if !self.inner_lr.is_finite() || self.inner_lr <= 0.0 {
            hanzo_ml::bail!(
                "Zen8TttConfig: inner_lr ({}) must be finite and > 0.0",
                self.inner_lr
            );
        }
        if !self.sparse_beta.is_finite() || self.sparse_beta <= 0.0 {
            hanzo_ml::bail!(
                "Zen8TttConfig: sparse_beta ({}) must be finite and > 0.0",
                self.sparse_beta
            );
        }
        if !self.max_gate.is_finite() || self.max_gate < 0.0 {
            hanzo_ml::bail!(
                "Zen8TttConfig: max_gate ({}) must be finite and >= 0.0",
                self.max_gate
            );
        }
        if self.evict_chunk_tokens < 4 {
            hanzo_ml::bail!(
                "Zen8TttConfig: evict_chunk_tokens ({}) must be >= 4 for cross-half Kai probe",
                self.evict_chunk_tokens
            );
        }
        Ok(())
    }

    /// Parse configuration from environment variables (`HANZO_ZEN8_TTT_EVICTION` /
    /// `HANZO_ZEN8_OVERLAY` plus optional hyperparameter overrides). Returns `None` when OFF.
    pub fn from_env() -> Option<Self> {
        let overlay_path =
            crate::engine_env_var(ENV_ENGINE_ZEN8_OVERLAY, ENV_ZEN8_OVERLAY)
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .map(PathBuf::from);

        let flag_raw =
            crate::engine_env_var(ENV_ENGINE_ZEN8_TTT_EVICTION, ENV_ZEN8_TTT_EVICTION).ok();
        let flag_on = flag_raw.as_deref().map(|s| {
            matches!(
                s.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        });

        let enabled = match (flag_on, overlay_path.is_some()) {
            (Some(false), _) => return None,
            (Some(true), _) | (None, true) => true,
            (None, false) => return None,
        };

        let mut cfg = Self::zen8();
        cfg.enabled = enabled;
        cfg.overlay_path = overlay_path;

        if let Ok(v) = std::env::var(ENV_ZEN8_TTT_FF_DIM) {
            if let Ok(n) = v.trim().parse::<usize>() {
                if n > 0 {
                    cfg.mem_ff_dim = n;
                }
            }
        }
        if let Ok(v) = std::env::var(ENV_ZEN8_KAI_TAU_GEN) {
            if let Ok(x) = v.trim().parse::<f32>() {
                if x.is_finite() {
                    cfg.kai_tau_gen = x;
                }
            }
        }
        if let Ok(v) = std::env::var(ENV_ZEN8_KAI_SURPRISE_FLOOR) {
            if let Ok(x) = v.trim().parse::<f32>() {
                if x.is_finite() && x >= 0.0 {
                    cfg.kai_surprise_floor = x;
                }
            }
        }
        if let Ok(v) = std::env::var(ENV_ZEN8_INNER_LR) {
            if let Ok(x) = v.trim().parse::<f32>() {
                if x.is_finite() && x > 0.0 {
                    cfg.inner_lr = x;
                }
            }
        }
        if let Ok(v) = std::env::var(ENV_ZEN8_MAX_GATE) {
            if let Ok(x) = v.trim().parse::<f32>() {
                if x.is_finite() && x >= 0.0 {
                    cfg.max_gate = x;
                }
            }
        }
        Some(cfg)
    }

    /// Parse a [`Zen8TttConfig`] from a TOML string.
    pub fn from_toml_str(toml_str: &str) -> anyhow::Result<Self> {
        let mut cfg: Self = toml::from_str(toml_str)?;
        if cfg.overlay_path.is_some() {
            cfg.enabled = true;
        }
        cfg.validate().map_err(|e| anyhow::anyhow!("{e}"))?;
        Ok(cfg)
    }

    /// Install this configuration in the global engine runtime slot.
    pub fn install(self) {
        if let Ok(mut guard) = global_zen8_ttt_slot().write() {
            *guard = if self.enabled { Some(self) } else { None };
        }
    }

    /// Clear the global engine runtime slot (disables Zen 8 Eviction-to-TTT-MLP).
    pub fn clear() {
        if let Ok(mut guard) = global_zen8_ttt_slot().write() {
            *guard = None;
        }
    }

    /// Read the active global [`Zen8TttConfig`], or `None` when disabled.
    pub fn global() -> Option<Self> {
        #[cfg(test)]
        if let Some(local) = THREAD_LOCAL_ZEN8_TTT.with(|cell| cell.borrow().clone()) {
            return local.filter(|cfg| cfg.enabled);
        }
        global_zen8_ttt_slot()
            .read()
            .ok()
            .and_then(|guard| guard.clone())
            .filter(|cfg| cfg.enabled)
    }

    /// Thread-local RAII override for parallel unit tests.
    #[cfg(test)]
    pub(crate) fn scoped_test_override(cfg: Option<Self>) -> ScopedZen8TttOverride {
        let prev = THREAD_LOCAL_ZEN8_TTT.with(|cell| cell.replace(Some(cfg)));
        ScopedZen8TttOverride { prev }
    }
}

// ============================================================================
// Deterministic Init & Backend-Agnostic Algebraic Helpers (CPU/Metal/CUDA/ROCm)
// ============================================================================

struct DetRng(u64);

impl DetRng {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32)
    }

    fn normal_f32(&mut self, std: f32) -> f32 {
        let u1 = self.next_f32().clamp(1e-7, 1.0 - 1e-7);
        let u2 = self.next_f32();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f32::consts::PI * u2;
        r * theta.cos() * std
    }
}

fn transpose_2d(data: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = data[r * cols + c];
        }
    }
    out
}

/// Deterministic block-orthonormal matrix `[rows, cols]` via per-block Modified Gram-Schmidt.
/// Bit-identical across CPU, Metal, ROCm, and CUDA.
fn block_ortho_matrix(rows: usize, cols: usize, block: usize, rng: &mut DetRng) -> Vec<f32> {
    let transpose = rows > cols;
    let (m, n) = if transpose { (cols, rows) } else { (rows, cols) };
    let blk = block.max(1).min(m);
    let mut mat = vec![0.0f32; m * n];
    let n_blocks = m.div_ceil(blk);
    let col_stride = (n / n_blocks).max(blk);
    for b_idx in 0..n_blocks {
        let r0 = b_idx * blk;
        let r1 = (r0 + blk).min(m);
        let r_cnt = r1 - r0;
        let c0 = (b_idx * col_stride).min(n.saturating_sub(r_cnt));
        let c1 = (c0 + col_stride).min(n).max(c0 + r_cnt);
        let c_cnt = c1 - c0;
        let mut vecs: Vec<Vec<f32>> = (0..r_cnt)
            .map(|_| (0..c_cnt).map(|_| rng.normal_f32(1.0)).collect())
            .collect();
        for i in 0..r_cnt {
            for j in 0..i {
                let dot: f32 = vecs[i].iter().zip(&vecs[j]).map(|(a, b)| a * b).sum();
                for k in 0..c_cnt {
                    let vjk = vecs[j][k];
                    vecs[i][k] -= dot * vjk;
                }
            }
            let norm = vecs[i].iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-8);
            for v in &mut vecs[i] {
                *v /= norm;
            }
            for k in 0..c_cnt {
                mat[(r0 + i) * n + (c0 + k)] = vecs[i][k];
            }
        }
    }
    if !transpose {
        mat
    } else {
        transpose_2d(&mat, m, n)
    }
}

fn l2_normalize_last(x: &Tensor) -> Result<Tensor> {
    let norm = (x.sqr()?.sum_keepdim(D::Minus1)? + 1e-6)?.sqrt()?;
    x.broadcast_div(&norm)
}

fn rms_norm_bounded(x: &Tensor, eps: f64) -> Result<Tensor> {
    let rms = (x.sqr()?.mean_keepdim(D::Minus1)? + eps)?.sqrt()?;
    x.broadcast_div(&rms)
}

fn sigmoid_op(x: &Tensor) -> Result<Tensor> {
    let xc = x.clamp(-40.0f32, 40.0f32)?;
    1.0 / (1.0 + xc.neg()?.exp()?)?
}

fn tanh_op(x: &Tensor) -> Result<Tensor> {
    let s = sigmoid_op(&(x * 2.0)?)?;
    (s * 2.0)? - 1.0
}

/// Overflow-safe exact smooth sparse activation `softplus(beta * z) / beta`:
/// uses `max(u, 0) + log(1 + exp(-|u|))` so large positive `u` never overflows to `inf`/`NaN`.
pub fn sparse_softplus_act(z: &Tensor, beta: f64) -> Result<Tensor> {
    let u = (z * beta)?;
    let pos = u.relu()?;
    let log_term = (1.0 + u.abs()?.neg()?.exp()?)?.log()?;
    pos.add(&log_term)? / beta
}

/// Exact derivative `d/dz [softplus(beta * z) / beta] = sigmoid(beta * z)`.
pub fn sparse_softplus_grad(z: &Tensor, beta: f64) -> Result<Tensor> {
    sigmoid_op(&(z * beta)?)
}

fn linear_last(x: &Tensor, w_out_in: &Tensor, bias: Option<&Tensor>) -> Result<Tensor> {
    let (b, s, in_d) = x.dims3()?;
    let out_d = w_out_in.dim(0)?;
    let x2 = x.reshape((b * s, in_d))?.contiguous()?;
    let wt = w_out_in.t()?.contiguous()?;
    let mut y = x2.matmul(&wt)?;
    if let Some(bv) = bias {
        y = y.broadcast_add(bv)?;
    }
    y.reshape((b, s, out_d))
}

// ============================================================================
// Per-Layer Slow Parameters (`Zen8TttLayerWeights`) & Sidecar Overlay Loader
// ============================================================================

/// Per-QSA-layer slow parameters for Zen 8 Eviction-to-TTT-MLP.
///
/// All weights are stored in `F32` on the target device for numerically crisp inner NLMS updates
/// and cross-half Kai epistemic probes across CPU, Metal, ROCm, and CUDA.
#[derive(Clone, Debug)]
pub struct Zen8TttLayerWeights {
    pub hidden_size: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub ff_dim: usize,
    /// Query projection `[H * Dh, D]`.
    pub w_q: Tensor,
    /// Key projection `[H * Dh, D]`.
    pub w_k: Tensor,
    /// Value projection `[H * Dh, D]`.
    pub w_v: Tensor,
    /// Output projection `[D, H * Dh]`.
    pub w_o: Tensor,
    /// Fast-weight layer 1 initialization `[H, Dh, F]`.
    pub w1_init: Tensor,
    /// Fast-weight layer 1 sparsity bias initialization `[H, 1, F]`.
    pub b1_init: Tensor,
    /// Fast-weight layer 2 initialization `[H, F, Dh]`.
    pub w2_init: Tensor,
    /// Fast-weight layer 2 output bias initialization `[H, 1, Dh]` (zero-anchored).
    pub b2_init: Tensor,
    /// Optional per-head slow inner learning rate logit `[H, 1, 1]`.
    pub theta_logit: Option<Tensor>,
    /// Optional per-head slow inner momentum logit `[H, 1, 1]`.
    pub eta_logit: Option<Tensor>,
    /// Optional per-head slow gentle decay logit `[H, 1, 1]`.
    pub alpha_logit: Option<Tensor>,
    /// Query-conditioned readout gate projection `[1, D]`.
    pub gate_w: Tensor,
    /// Query-conditioned readout gate bias `[1]`.
    pub gate_b: Tensor,
    /// Query-conditioned readout norm sensitivity `[1]`.
    pub gate_r_weight: Tensor,
    /// Master residual readout scalar `[1]` — **ZERO-INITIALIZED (`0.0`)** for bit-exact Step-0
    /// Zen 7 identity!
    pub gamma_ttt: Tensor,
}

impl Zen8TttLayerWeights {
    /// Deterministic orthogonal upcycle initialization (`W_Q = W_K`, `W_O = W_V^T`, sparse
    /// `b1_init = -1.15`, zero-centered `w2_init`, exact-zero `gamma_ttt = 0.0`).
    pub fn new_orthogonal(
        hidden_size: usize,
        cfg: &Zen8TttConfig,
        device: &Device,
        seed: u64,
    ) -> Result<Self> {
        cfg.validate()?;
        let mut rng = DetRng::new(seed);
        let d = hidden_size;
        let nh = cfg.num_heads;
        let dh = cfg.mem_head_dim;
        let ff = cfg.mem_ff_dim;
        let hd_tot = nh * dh;

        let wq = block_ortho_matrix(hd_tot, d, dh, &mut rng);
        let wk = wq.clone();
        let wv = block_ortho_matrix(hd_tot, d, dh, &mut rng);
        let wo = transpose_2d(&wv, hd_tot, d);

        // Keys are L2-normalized (||k||_2 = 1.0), so Var(k . w1_j) = s1^2 independent of dh.
        // s1 = 1.2 with sparse margin b1 = -1.15 activates ~17% of neurons selectively per key.
        let s1 = 1.2f32;
        let w1_v: Vec<f32> = (0..nh * dh * ff).map(|_| rng.normal_f32(s1)).collect();
        let b1_v = vec![-1.15f32; nh * ff];
        let s2 = 0.01 / (ff as f32).sqrt();
        let w2_v: Vec<f32> = (0..nh * ff * dh).map(|_| rng.normal_f32(s2)).collect();
        let b2_v = vec![0.0f32; nh * dh];
        let gw_v: Vec<f32> = (0..d).map(|_| rng.normal_f32(0.02)).collect();

        Ok(Self {
            hidden_size: d,
            num_heads: nh,
            head_dim: dh,
            ff_dim: ff,
            w_q: Tensor::from_vec(wq, (hd_tot, d), device)?,
            w_k: Tensor::from_vec(wk, (hd_tot, d), device)?,
            w_v: Tensor::from_vec(wv, (hd_tot, d), device)?,
            w_o: Tensor::from_vec(wo, (d, hd_tot), device)?,
            w1_init: Tensor::from_vec(w1_v, (nh, dh, ff), device)?,
            b1_init: Tensor::from_vec(b1_v, (nh, 1, ff), device)?,
            w2_init: Tensor::from_vec(w2_v, (nh, ff, dh), device)?,
            b2_init: Tensor::from_vec(b2_v, (nh, 1, dh), device)?,
            theta_logit: None,
            eta_logit: None,
            alpha_logit: None,
            gate_w: Tensor::from_vec(gw_v, (1, d), device)?,
            gate_b: Tensor::from_vec(vec![-0.5f32], (1,), device)?,
            gate_r_weight: Tensor::from_vec(vec![0.5f32], (1,), device)?,
            gamma_ttt: Tensor::from_vec(vec![0.0f32], (1,), device)?,
        })
    }

    /// Return a copy of these weights with `gamma_ttt` set to `val` (e.g., `1.0` to activate
    /// readout or `0.0` for exact Step-0 Zen 7 identity).
    pub fn with_gamma_ttt(mut self, val: f32) -> Result<Self> {
        let dev = self.gamma_ttt.device().clone();
        self.gamma_ttt = Tensor::from_vec(vec![val], (1,), &dev)?;
        Ok(self)
    }

    /// Project hidden states `[B, S, D]` into L2-normalized multi-head `(K, V)` `[B, H, S, Dh]`.
    pub fn project_kv(&self, x: &Tensor) -> Result<(Tensor, Tensor)> {
        let (b, s, _) = x.dims3()?;
        let x32 = if x.dtype() == DType::F32 {
            x.clone()
        } else {
            x.to_dtype(DType::F32)?
        };
        let k = linear_last(&x32, &self.w_k, None)?
            .reshape((b, s, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let v = linear_last(&x32, &self.w_v, None)?
            .reshape((b, s, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        Ok((l2_normalize_last(&k)?, l2_normalize_last(&v)?))
    }

    /// Project query hidden states `[B, S, D]` into L2-normalized multi-head `Q` `[B, H, S, Dh]`.
    pub fn project_q(&self, x: &Tensor) -> Result<Tensor> {
        let (b, s, _) = x.dims3()?;
        let x32 = if x.dtype() == DType::F32 {
            x.clone()
        } else {
            x.to_dtype(DType::F32)?
        };
        let q = linear_last(&x32, &self.w_q, None)?
            .reshape((b, s, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        l2_normalize_last(&q)
    }

    /// Validate all tensor shapes inside this layer weight struct.
    pub fn validate_shapes(&self, layer_id: usize) -> Result<()> {
        let hd_tot = self.num_heads * self.head_dim;
        let check = |name: &str, t: &Tensor, expected: &[usize]| -> Result<()> {
            if t.dims() != expected {
                hanzo_ml::bail!(
                    "Zen8TttOverlay layer {layer_id}: tensor '{name}' has shape {:?}, expected {:?}",
                    t.dims(),
                    expected
                );
            }
            Ok(())
        };
        check("w_q", &self.w_q, &[hd_tot, self.hidden_size])?;
        check("w_k", &self.w_k, &[hd_tot, self.hidden_size])?;
        check("w_v", &self.w_v, &[hd_tot, self.hidden_size])?;
        check("w_o", &self.w_o, &[self.hidden_size, hd_tot])?;
        check(
            "w1_init",
            &self.w1_init,
            &[self.num_heads, self.head_dim, self.ff_dim],
        )?;
        check(
            "b1_init",
            &self.b1_init,
            &[self.num_heads, 1, self.ff_dim],
        )?;
        check(
            "w2_init",
            &self.w2_init,
            &[self.num_heads, self.ff_dim, self.head_dim],
        )?;
        check(
            "b2_init",
            &self.b2_init,
            &[self.num_heads, 1, self.head_dim],
        )?;
        check("gate_w", &self.gate_w, &[1, self.hidden_size])?;
        check("gate_b", &self.gate_b, &[1])?;
        check("gate_r_weight", &self.gate_r_weight, &[1])?;
        check("gamma_ttt", &self.gamma_ttt, &[1])?;
        if let Some(ref t) = self.theta_logit {
            check("theta_logit", t, &[self.num_heads, 1, 1])?;
        }
        if let Some(ref t) = self.eta_logit {
            check("eta_logit", t, &[self.num_heads, 1, 1])?;
        }
        if let Some(ref t) = self.alpha_logit {
            check("alpha_logit", t, &[self.num_heads, 1, 1])?;
        }
        Ok(())
    }

    /// Total scalar parameter count in this layer's slow overlay weights.
    pub fn param_count(&self) -> usize {
        self.w_q.elem_count()
            + self.w_k.elem_count()
            + self.w_v.elem_count()
            + self.w_o.elem_count()
            + self.w1_init.elem_count()
            + self.b1_init.elem_count()
            + self.w2_init.elem_count()
            + self.b2_init.elem_count()
            + self.theta_logit.as_ref().map_or(0, Tensor::elem_count)
            + self.eta_logit.as_ref().map_or(0, Tensor::elem_count)
            + self.alpha_logit.as_ref().map_or(0, Tensor::elem_count)
            + self.gate_w.elem_count()
            + self.gate_b.elem_count()
            + self.gate_r_weight.elem_count()
            + self.gamma_ttt.elem_count()
    }
}

/// Multi-layer Zen 8 TTT-MLP sidecar overlay (`zen8_satori_v1_overlay.safetensors`), keyed by
/// physical decoder layer index (e.g., Zen 7 QSA layers `[3, 7, 11, 15, 19, 23, 27, 31, 35, 39]`).
#[derive(Clone, Debug)]
pub struct Zen8TttOverlay {
    pub layers: BTreeMap<usize, Zen8TttLayerWeights>,
    pub schema: String,
    pub source_path: Option<PathBuf>,
}

fn parse_layer_key(key: &str) -> Option<(usize, &'static str, &str)> {
    if let Some(rest) = key.strip_prefix("model.layers.") {
        let (lid_str, tail) = rest.split_once(".zen8_ttt.")?;
        let lid = lid_str.parse::<usize>().ok()?;
        return Some((lid, "model.layers.zen8_ttt", tail));
    }
    if let Some(rest) = key.strip_prefix("zen8_satori.layers.") {
        let (lid_str, tail) = rest.split_once('.')?;
        let lid = lid_str.parse::<usize>().ok()?;
        return Some((lid, "zen8_satori.layers", tail));
    }
    None
}

fn reshape_bias_3d(t: Tensor, h: usize, d: usize, name: &str) -> Result<Tensor> {
    if t.dims() == [h, 1, d] {
        Ok(t)
    } else if t.dims() == [h, d] {
        t.reshape((h, 1, d))
    } else {
        hanzo_ml::bail!(
            "Zen8TttOverlay: bias '{name}' has shape {:?}, expected [{h}, 1, {d}] or [{h}, {d}]",
            t.dims()
        )
    }
}

fn reshape_scalar_1d(t: Tensor, name: &str) -> Result<Tensor> {
    if t.elem_count() == 1 {
        t.reshape((1,))
    } else {
        hanzo_ml::bail!(
            "Zen8TttOverlay: scalar '{name}' has shape {:?}, expected 1 element",
            t.dims()
        )
    }
}

impl Zen8TttOverlay {
    /// Build a zero-overlay deterministic orthogonal Zen 8 TTT overlay for the given physical
    /// QSA layer indices (all layers start with `gamma_ttt == 0.0` -> bit-exact Zen 7 identity).
    pub fn new_orthogonal_for_layers(
        qsa_layer_ids: &[usize],
        hidden_size: usize,
        cfg: &Zen8TttConfig,
        device: &Device,
    ) -> Result<Self> {
        let mut layers = BTreeMap::new();
        for &lid in qsa_layer_ids {
            let w = Zen8TttLayerWeights::new_orthogonal(
                hidden_size,
                cfg,
                device,
                202_600u64.wrapping_add(lid as u64),
            )?;
            layers.insert(lid, w);
        }
        Ok(Self {
            layers,
            schema: "zen8_ttt_orthogonal_init/v1".to_string(),
            source_path: None,
        })
    }

    /// Load a Zen 8 TTT-MLP sidecar overlay from a `.safetensors` file.
    ///
    /// Supports both canonical key schemas:
    /// - `model.layers.{L}.zen8_ttt.{w_q, w_k, w_v, w_o, w1_init, b1_init, w2_init, [b2_init], gate_w, gate_b, gate_r_weight, gamma_ttt}`
    /// - `zen8_satori.layers.{L}.{ttt_q_proj, ttt_k_proj, ttt_v_proj, ttt_o_proj, ttt_w1_0, ttt_b1_0, ttt_w2_0, [ttt_b2_0], ttt_gate_w, ttt_gate_b, ttt_gate_wr, ttt_gamma}`
    ///
    /// Rejects any forbidden LoRA tensors and fails fast on missing required keys or shape mismatches.
    pub fn from_safetensors(path: &Path, device: &Device) -> Result<Self> {
        if !path.is_file() {
            hanzo_ml::bail!(
                "Zen8TttOverlay: safetensors file not found at '{}'",
                path.display()
            );
        }
        let raw_map = hanzo_ml::safetensors::load(path, device)?;
        if raw_map.is_empty() {
            hanzo_ml::bail!(
                "Zen8TttOverlay: safetensors file '{}' contains no tensors",
                path.display()
            );
        }

        let mut layer_ids: BTreeSet<usize> = BTreeSet::new();
        let mut detected_schema: Option<&'static str> = None;
        for key in raw_map.keys() {
            if key.to_ascii_lowercase().contains("lora") {
                hanzo_ml::bail!(
                    "Zen8TttOverlay: forbidden LoRA tensor '{key}' in '{}'",
                    path.display()
                );
            }
            if let Some((lid, schema, _)) = parse_layer_key(key) {
                layer_ids.insert(lid);
                detected_schema.get_or_insert(schema);
            }
        }
        if layer_ids.is_empty() {
            hanzo_ml::bail!(
                "Zen8TttOverlay: no 'model.layers.{{L}}.zen8_ttt.*' or 'zen8_satori.layers.{{L}}.ttt_*' tensors found in '{}'",
                path.display()
            );
        }

        let get_f32 = |lid: usize, canonical: &str, satori_alias: &str| -> Result<Tensor> {
            let k1 = format!("model.layers.{lid}.zen8_ttt.{canonical}");
            let k2 = format!("zen8_satori.layers.{lid}.{satori_alias}");
            let t = raw_map
                .get(&k1)
                .or_else(|| raw_map.get(&k2))
                .ok_or_else(|| {
                    hanzo_ml::Error::Msg(format!(
                        "Zen8TttOverlay: missing required key '{k1}' (or '{k2}') in '{}'",
                        path.display()
                    ))
                })?;
            if t.dtype() == DType::F32 {
                Ok(t.contiguous()?)
            } else {
                t.to_dtype(DType::F32)?.contiguous()
            }
        };

        let get_opt_f32 = |lid: usize, canonical: &str, satori_alias: &str| -> Result<Option<Tensor>> {
            let k1 = format!("model.layers.{lid}.zen8_ttt.{canonical}");
            let k2 = format!("zen8_satori.layers.{lid}.{satori_alias}");
            match raw_map.get(&k1).or_else(|| raw_map.get(&k2)) {
                Some(t) => {
                    let t32 = if t.dtype() == DType::F32 {
                        t.contiguous()?
                    } else {
                        t.to_dtype(DType::F32)?.contiguous()?
                    };
                    Ok(Some(t32))
                }
                None => Ok(None),
            }
        };

        let mut layers = BTreeMap::new();
        for lid in layer_ids {
            let w_q = get_f32(lid, "w_q", "ttt_q_proj")?;
            let w_k = get_f32(lid, "w_k", "ttt_k_proj")?;
            let w_v = get_f32(lid, "w_v", "ttt_v_proj")?;
            let w_o = get_f32(lid, "w_o", "ttt_o_proj")?;
            let w1_init = get_f32(lid, "w1_init", "ttt_w1_0")?;
            let b1_raw = get_f32(lid, "b1_init", "ttt_b1_0")?;
            let w2_init = get_f32(lid, "w2_init", "ttt_w2_0")?;

            let (num_heads, head_dim, ff_dim) = w1_init.dims3().map_err(|_| {
                hanzo_ml::Error::Msg(format!(
                    "Zen8TttOverlay layer {lid}: w1_init must be 3D [H, Dh, F], got {:?}",
                    w1_init.dims()
                ))
            })?;
            let hidden_size = w_q.dim(1)?;

            let b1_init = reshape_bias_3d(b1_raw, num_heads, ff_dim, "b1_init")?;
            let b2_init = match get_opt_f32(lid, "b2_init", "ttt_b2_0")? {
                Some(b2_raw) => reshape_bias_3d(b2_raw, num_heads, head_dim, "b2_init")?,
                None => Tensor::zeros((num_heads, 1, head_dim), DType::F32, device)?,
            };

            let gate_w_raw = get_f32(lid, "gate_w", "ttt_gate_w")?;
            let gate_w = if gate_w_raw.dims() == [hidden_size] {
                gate_w_raw.reshape((1, hidden_size))?
            } else {
                gate_w_raw
            };
            let gate_b = reshape_scalar_1d(get_f32(lid, "gate_b", "ttt_gate_b")?, "gate_b")?;
            let gate_r_weight = reshape_scalar_1d(
                get_f32(lid, "gate_r_weight", "ttt_gate_wr")?,
                "gate_r_weight",
            )?;
            let gamma_ttt =
                reshape_scalar_1d(get_f32(lid, "gamma_ttt", "ttt_gamma")?, "gamma_ttt")?;

            let theta_logit = get_opt_f32(lid, "theta_logit", "ttt_theta_logit")?;
            let eta_logit = get_opt_f32(lid, "eta_logit", "ttt_eta_logit")?;
            let alpha_logit = get_opt_f32(lid, "alpha_logit", "ttt_alpha_logit")?;

            let lw = Zen8TttLayerWeights {
                hidden_size,
                num_heads,
                head_dim,
                ff_dim,
                w_q,
                w_k,
                w_v,
                w_o,
                w1_init,
                b1_init,
                w2_init,
                b2_init,
                theta_logit,
                eta_logit,
                alpha_logit,
                gate_w,
                gate_b,
                gate_r_weight,
                gamma_ttt,
            };
            lw.validate_shapes(lid)?;
            layers.insert(lid, lw);
        }

        Ok(Self {
            layers,
            schema: detected_schema.unwrap_or("unknown").to_string(),
            source_path: Some(path.to_path_buf()),
        })
    }

    /// Save this overlay to a `.safetensors` file using either `model.layers.{L}.zen8_ttt.*`
    /// (`satori_keys == false`) or `zen8_satori.layers.{L}.ttt_*` (`satori_keys == true`).
    pub fn save_safetensors(&self, path: &Path, satori_keys: bool) -> Result<()> {
        let mut map: std::collections::HashMap<String, Tensor> = std::collections::HashMap::new();
        for (&lid, w) in &self.layers {
            let mut put = |canonical: &str, satori: &str, t: &Tensor| -> Result<()> {
                let key = if satori_keys {
                    format!("zen8_satori.layers.{lid}.{satori}")
                } else {
                    format!("model.layers.{lid}.zen8_ttt.{canonical}")
                };
                map.insert(key, t.to_device(&Device::Cpu)?.contiguous()?);
                Ok(())
            };
            put("w_q", "ttt_q_proj", &w.w_q)?;
            put("w_k", "ttt_k_proj", &w.w_k)?;
            put("w_v", "ttt_v_proj", &w.w_v)?;
            put("w_o", "ttt_o_proj", &w.w_o)?;
            put("w1_init", "ttt_w1_0", &w.w1_init)?;
            put("b1_init", "ttt_b1_0", &w.b1_init)?;
            put("w2_init", "ttt_w2_0", &w.w2_init)?;
            put("b2_init", "ttt_b2_0", &w.b2_init)?;
            if let Some(ref t) = w.theta_logit {
                put("theta_logit", "ttt_theta_logit", t)?;
            }
            if let Some(ref t) = w.eta_logit {
                put("eta_logit", "ttt_eta_logit", t)?;
            }
            if let Some(ref t) = w.alpha_logit {
                put("alpha_logit", "ttt_alpha_logit", t)?;
            }
            put("gate_w", "ttt_gate_w", &w.gate_w)?;
            put("gate_b", "ttt_gate_b", &w.gate_b)?;
            put("gate_r_weight", "ttt_gate_wr", &w.gate_r_weight)?;
            put("gamma_ttt", "ttt_gamma", &w.gamma_ttt)?;
        }
        hanzo_ml::safetensors::save(&map, path)
    }

    /// Lookup slow weights for physical decoder layer `phys_layer` (falling back to QSA ordinal
    /// `ordinal` if the overlay was keyed by 0-based QSA ordinal).
    pub fn layer(&self, phys_layer: usize, ordinal: usize) -> Option<&Zen8TttLayerWeights> {
        self.layers
            .get(&phys_layer)
            .or_else(|| self.layers.get(&ordinal))
    }

    pub fn layer_ids(&self) -> Vec<usize> {
        self.layers.keys().copied().collect()
    }

    pub fn total_params(&self) -> usize {
        self.layers.values().map(Zen8TttLayerWeights::param_count).sum()
    }
}

// ============================================================================
// Per-Sequence Transactional Fast State (`Zen8TttLayerState` & Kai Eviction)
// ============================================================================

/// Telemetry receipt from a single Kai-gated eviction consolidation attempt.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KaiConsolidationDecision {
    pub chunk_tokens: usize,
    pub pre_update_rms: f32,
    pub mse_half2_before: f32,
    pub mse_half2_after: f32,
    pub delta_gen: f32,
    pub accepted: bool,
    pub short_circuited_surprise: bool,
    pub delta_l2: f32,
}

/// Bit-exact transactional snapshot of [`Zen8TttLayerState`].
#[derive(Clone, Debug)]
pub struct Zen8TttSnapshot {
    w1: Tensor,
    b1: Tensor,
    w2: Tensor,
    b2: Tensor,
    zone2_u: Option<Tensor>,
    pending_evict_u: Option<Tensor>,
    evictions_seen: u64,
    evictions_accepted: u64,
    evictions_rejected_surprise: u64,
    evictions_rejected_kai: u64,
    tokens_absorbed: u64,
    last_delta_gen: f32,
    last_delta_l2: f32,
}

/// Per-sequence, per-QSA-layer O(1) transactional fast-weight state for Zen 8 Eviction-to-TTT-MLP.
///
/// Stored cleanly alongside `qsa_sliding` in [`super::HybridCache`] and
/// [`crate::sequence::Sequence`] so concurrent / interleaved requests stay 100% isolated.
#[derive(Clone, Debug)]
pub struct Zen8TttLayerState {
    pub w1: Tensor, // [B, H, Dh, F]
    pub b1: Tensor, // [B, H, 1, F]
    pub w2: Tensor, // [B, H, F, Dh]
    pub b2: Tensor, // [B, H, 1, Dh]
    w1_0: Tensor,   // immutable init anchor [B, H, Dh, F]
    b1_0: Tensor,   // immutable init anchor [B, H, 1, F]
    w2_0: Tensor,   // immutable init anchor [B, H, F, Dh]
    b2_0: Tensor,   // immutable init anchor [B, H, 1, Dh]
    pub config: Zen8TttConfig,
    pub batch_size: usize,
    /// Strictly O(W) hidden-state staging buffer tracking tokens currently inside Zone 2 (`window`)
    /// so evicted tokens not promoted to Zone 1 landmarks can be absorbed into `(w1, b1, w2)`.
    zone2_u: Option<Tensor>,
    /// Strictly O(evict_chunk_tokens) accumulator of unpromoted evicted tokens waiting for a full
    /// Kai cross-half consolidation chunk (`>= 4` tokens).
    pending_evict_u: Option<Tensor>,
    pub evictions_seen: u64,
    pub evictions_accepted: u64,
    pub evictions_rejected_surprise: u64,
    pub evictions_rejected_kai: u64,
    pub tokens_absorbed: u64,
    pub last_delta_gen: f32,
    pub last_delta_l2: f32,
}

impl Zen8TttLayerState {
    /// Initialize a fresh fast-weight state from slow layer weights for `batch_size` sequences.
    pub fn new(
        weights: &Zen8TttLayerWeights,
        config: Zen8TttConfig,
        batch_size: usize,
    ) -> Result<Self> {
        let b = batch_size.max(1);
        let nh = weights.num_heads;
        let dh = weights.head_dim;
        let ff = weights.ff_dim;
        let w1_0 = weights
            .w1_init
            .unsqueeze(0)?
            .broadcast_as((b, nh, dh, ff))?
            .contiguous()?;
        let b1_0 = weights
            .b1_init
            .unsqueeze(0)?
            .broadcast_as((b, nh, 1, ff))?
            .contiguous()?;
        let w2_0 = weights
            .w2_init
            .unsqueeze(0)?
            .broadcast_as((b, nh, ff, dh))?
            .contiguous()?;
        let b2_0 = weights
            .b2_init
            .unsqueeze(0)?
            .broadcast_as((b, nh, 1, dh))?
            .contiguous()?;

        Ok(Self {
            w1: w1_0.copy()?,
            b1: b1_0.copy()?,
            w2: w2_0.copy()?,
            b2: b2_0.copy()?,
            w1_0,
            b1_0,
            w2_0,
            b2_0,
            config,
            batch_size: b,
            zone2_u: None,
            pending_evict_u: None,
            evictions_seen: 0,
            evictions_accepted: 0,
            evictions_rejected_surprise: 0,
            evictions_rejected_kai: 0,
            tokens_absorbed: 0,
            last_delta_gen: 0.0,
            last_delta_l2: 0.0,
        })
    }

    /// Exact O(1) memory footprint (in bytes) of the F32 fast weights `(w1, b1, w2, b2)`.
    pub fn fast_state_bytes(&self) -> usize {
        (self.w1.elem_count() + self.b1.elem_count() + self.w2.elem_count() + self.b2.elem_count())
            * 4
    }

    /// Number of tokens currently staged in the O(W) Zone 2 hidden-state mirror.
    pub fn staged_zone2_tokens(&self) -> usize {
        self.zone2_u.as_ref().and_then(|t| t.dim(1).ok()).unwrap_or(0)
    }

    /// Number of unpromoted evicted tokens awaiting the next Kai consolidation chunk.
    pub fn pending_evict_tokens(&self) -> usize {
        self.pending_evict_u
            .as_ref()
            .and_then(|t| t.dim(1).ok())
            .unwrap_or(0)
    }

    /// Check whether this state matches the target slow weights shape and batch size.
    pub fn matches_shape(&self, weights: &Zen8TttLayerWeights, batch_size: usize) -> bool {
        self.batch_size == batch_size.max(1)
            && self.w1.dims()
                == [
                    self.batch_size,
                    weights.num_heads,
                    weights.head_dim,
                    weights.ff_dim,
                ]
    }

    /// Take a deep, isolated transactional snapshot (`rollback` restores `max_abs_diff == 0.0`).
    pub fn snapshot(&self) -> Result<Zen8TttSnapshot> {
        Ok(Zen8TttSnapshot {
            w1: self.w1.copy()?,
            b1: self.b1.copy()?,
            w2: self.w2.copy()?,
            b2: self.b2.copy()?,
            zone2_u: match &self.zone2_u {
                Some(t) => Some(t.copy()?),
                None => None,
            },
            pending_evict_u: match &self.pending_evict_u {
                Some(t) => Some(t.copy()?),
                None => None,
            },
            evictions_seen: self.evictions_seen,
            evictions_accepted: self.evictions_accepted,
            evictions_rejected_surprise: self.evictions_rejected_surprise,
            evictions_rejected_kai: self.evictions_rejected_kai,
            tokens_absorbed: self.tokens_absorbed,
            last_delta_gen: self.last_delta_gen,
            last_delta_l2: self.last_delta_l2,
        })
    }

    /// Restore fast weights, staging buffers, and telemetry counters bit-for-bit from `snap`.
    pub fn rollback(&mut self, snap: &Zen8TttSnapshot) -> Result<()> {
        self.w1 = snap.w1.copy()?;
        self.b1 = snap.b1.copy()?;
        self.w2 = snap.w2.copy()?;
        self.b2 = snap.b2.copy()?;
        self.zone2_u = match &snap.zone2_u {
            Some(t) => Some(t.copy()?),
            None => None,
        };
        self.pending_evict_u = match &snap.pending_evict_u {
            Some(t) => Some(t.copy()?),
            None => None,
        };
        self.evictions_seen = snap.evictions_seen;
        self.evictions_accepted = snap.evictions_accepted;
        self.evictions_rejected_surprise = snap.evictions_rejected_surprise;
        self.evictions_rejected_kai = snap.evictions_rejected_kai;
        self.tokens_absorbed = snap.tokens_absorbed;
        self.last_delta_gen = snap.last_delta_gen;
        self.last_delta_l2 = snap.last_delta_l2;
        Ok(())
    }

    /// Reset fast weights to their initial values `(w1_init, b1_init, w2_init, b2_init)` and clear
    /// staging buffers and counters for a new sequence.
    pub fn reset(&mut self) -> Result<()> {
        self.w1 = self.w1_0.copy()?;
        self.b1 = self.b1_0.copy()?;
        self.w2 = self.w2_0.copy()?;
        self.b2 = self.b2_0.copy()?;
        self.zone2_u = None;
        self.pending_evict_u = None;
        self.evictions_seen = 0;
        self.evictions_accepted = 0;
        self.evictions_rejected_surprise = 0;
        self.evictions_rejected_kai = 0;
        self.tokens_absorbed = 0;
        self.last_delta_gen = 0.0;
        self.last_delta_l2 = 0.0;
        Ok(())
    }

    /// Stage the portion of `u_sub` (`[B, sub_n, D]`) written at logical positions
    /// `[logical_start .. logical_start + sub_n)` that lands inside Zone 2 (`>= zone2_start`).
    pub fn append_zone2_hidden(
        &mut self,
        u_sub: &Tensor,
        logical_start: usize,
        zone2_start: usize,
    ) -> Result<()> {
        let sub_n = u_sub.dim(1)?;
        let start_in_sub = zone2_start.saturating_sub(logical_start);
        if start_in_sub >= sub_n {
            return Ok(());
        }
        let slice = u_sub
            .narrow(1, start_in_sub, sub_n - start_in_sub)?
            .contiguous()?;
        self.zone2_u = Some(match self.zone2_u.take() {
            Some(prev) => Tensor::cat(&[&prev, &slice], 1)?.contiguous()?,
            None => slice,
        });
        Ok(())
    }

    /// Eviction-boundary hook invoked whenever `QsaSlidingLayerState::evict_if_needed_with_report`
    /// evicts `report.delta > 0` tokens from Zone 2.
    ///
    /// Pops the oldest `report.delta` tokens from `zone2_u`, filters to ONLY those groups NOT
    /// promoted to Zone 1 landmarks, accumulates them into `pending_evict_u`, and runs
    /// [`Self::consolidate_evicted_chunk`] whenever at least `config.evict_chunk_tokens` unpromoted
    /// evicted tokens are ready.
    pub fn on_zone2_eviction(
        &mut self,
        weights: &Zen8TttLayerWeights,
        report: &QsaEvictionReport,
        ratio: usize,
    ) -> Result<Vec<KaiConsolidationDecision>> {
        if report.delta == 0 {
            return Ok(Vec::new());
        }
        let Some(z2_buf) = self.zone2_u.take() else {
            return Ok(Vec::new());
        };
        let z2_len = z2_buf.dim(1)?;
        let pop_len = report.delta.min(z2_len);
        let popped = z2_buf.narrow(1, 0, pop_len)?.contiguous()?;
        if z2_len > pop_len {
            self.zone2_u = Some(z2_buf.narrow(1, pop_len, z2_len - pop_len)?.contiguous()?);
        }

        // Gather only evicted groups NOT promoted to Zone 1 landmarks.
        let mut unpromoted_slices: Vec<Tensor> = Vec::new();
        for (g, &promoted) in report.promoted_groups.iter().enumerate() {
            if !promoted {
                let start = g * ratio;
                if start + ratio <= pop_len {
                    unpromoted_slices.push(popped.narrow(1, start, ratio)?.contiguous()?);
                }
            }
        }
        if !unpromoted_slices.is_empty() {
            let unpromoted = if unpromoted_slices.len() == 1 {
                unpromoted_slices.pop().unwrap()
            } else {
                let refs: Vec<&Tensor> = unpromoted_slices.iter().collect();
                Tensor::cat(&refs, 1)?.contiguous()?
            };
            self.pending_evict_u = Some(match self.pending_evict_u.take() {
                Some(prev) => Tensor::cat(&[&prev, &unpromoted], 1)?.contiguous()?,
                None => unpromoted,
            });
        }

        // Consolidate in fixed-size chunks >= 4 so cross-half Kai probing is always well-conditioned.
        let chunk_sz = self.config.evict_chunk_tokens.max(4);
        let mut decisions = Vec::new();
        while let Some(pending) = self.pending_evict_u.take() {
            let plen = pending.dim(1)?;
            if plen < chunk_sz {
                self.pending_evict_u = Some(pending);
                break;
            }
            let chunk = pending.narrow(1, 0, chunk_sz)?.contiguous()?;
            if plen > chunk_sz {
                self.pending_evict_u = Some(
                    pending
                        .narrow(1, chunk_sz, plen - chunk_sz)?
                        .contiguous()?,
                );
            }
            decisions.push(self.consolidate_evicted_chunk(weights, &chunk)?);
        }
        Ok(decisions)
    }

    /// Flush any remaining `pending_evict_u` buffer if it holds `>= 4` tokens.
    pub fn flush_pending_evictions(
        &mut self,
        weights: &Zen8TttLayerWeights,
    ) -> Result<Option<KaiConsolidationDecision>> {
        let Some(pending) = self.pending_evict_u.take() else {
            return Ok(None);
        };
        if pending.dim(1)? < 4 {
            self.pending_evict_u = Some(pending);
            return Ok(None);
        }
        Ok(Some(self.consolidate_evicted_chunk(weights, &pending)?))
    }

    fn mlp_forward(
        k: &Tensor,
        w1: &Tensor,
        b1: &Tensor,
        w2: &Tensor,
        b2: &Tensor,
        beta: f64,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let z = k.matmul(w1)?.broadcast_add(b1)?;
        let h = sparse_softplus_act(&z, beta)?;
        let pred = h.matmul(w2)?.broadcast_add(b2)?;
        Ok((pred, z, h))
    }

    /// Unsupervised 2-stage Kai-Gated Eviction-to-TTT-MLP Consolidation on an evicted hidden chunk
    /// `evicted_u: [B, E, D]` (`E >= 4`).
    ///
    /// 1. Compute predictive surprise RMS (`||pred - v||_2`); short-circuit if `< kai_surprise_floor`.
    /// 2. Run virtual 1-step cross-half sparse NLMS probe (Half 1 -> Half 2) to measure
    ///    `Delta_gen = (MSE_before - MSE_after) / (MSE_before + 1e-6)`; reject random/aleatoric
    ///    chunks (`Delta_gen < kai_tau_gen`) with **zero** fast-weight mutation (`delta_l2 == 0.0`).
    /// 3. Apply `config.inner_steps` sparse `softplus(6z)/6` + NLMS updates to `(w1, b1, w2)` on
    ///    accepted structured chunks.
    pub fn consolidate_evicted_chunk(
        &mut self,
        weights: &Zen8TttLayerWeights,
        evicted_u: &Tensor,
    ) -> Result<KaiConsolidationDecision> {
        let (_b, e_len, _d) = evicted_u.dims3()?;
        self.evictions_seen = self.evictions_seen.saturating_add(1);
        if e_len < 4 {
            self.evictions_rejected_surprise = self.evictions_rejected_surprise.saturating_add(1);
            return Ok(KaiConsolidationDecision {
                chunk_tokens: e_len,
                pre_update_rms: 0.0,
                mse_half2_before: 0.0,
                mse_half2_after: 0.0,
                delta_gen: 0.0,
                accepted: false,
                short_circuited_surprise: true,
                delta_l2: 0.0,
            });
        }

        let beta = f64::from(self.config.sparse_beta);
        let (k, v) = weights.project_kv(evicted_u)?;
        let n_pairs = e_len - 1;
        let k_all = k.narrow(2, 0, n_pairs)?.contiguous()?;
        let v_all = v.narrow(2, 1, n_pairs)?.contiguous()?;

        // Stage 1: Dimension-invariant predictive surprise RMS on unit-norm v in R^{Dh}.
        let (pred_all, _, _) =
            Self::mlp_forward(&k_all, &self.w1, &self.b1, &self.w2, &self.b2, beta)?;
        let pre_rms = pred_all
            .sub(&v_all)?
            .sqr()?
            .sum_keepdim(D::Minus1)?
            .mean_all()?
            .sqrt()?
            .to_device(&Device::Cpu)?
            .to_scalar::<f32>()?;

        if pre_rms < self.config.kai_surprise_floor {
            self.evictions_rejected_surprise = self.evictions_rejected_surprise.saturating_add(1);
            self.last_delta_gen = 0.0;
            self.last_delta_l2 = 0.0;
            return Ok(KaiConsolidationDecision {
                chunk_tokens: e_len,
                pre_update_rms: pre_rms,
                mse_half2_before: pre_rms * pre_rms,
                mse_half2_after: pre_rms * pre_rms,
                delta_gen: 0.0,
                accepted: false,
                short_circuited_surprise: true,
                delta_l2: 0.0,
            });
        }

        // Stage 2: Virtual 1-step cross-half NLMS epistemic generalization probe (Half 1 -> Half 2).
        let half = (n_pairs / 2).max(1);
        let rem = n_pairs - half;
        let k1 = k_all.narrow(2, 0, half)?.contiguous()?;
        let v1 = v_all.narrow(2, 0, half)?.contiguous()?;
        let k2 = k_all.narrow(2, half, rem)?.contiguous()?;
        let v2 = v_all.narrow(2, half, rem)?.contiguous()?;

        let (p2_before, _, _) =
            Self::mlp_forward(&k2, &self.w1, &self.b1, &self.w2, &self.b2, beta)?;
        let mse2_before = p2_before
            .sub(&v2)?
            .sqr()?
            .mean_all()?
            .to_device(&Device::Cpu)?
            .to_scalar::<f32>()?;

        let (p1, z1, h1) = Self::mlp_forward(&k1, &self.w1, &self.b1, &self.w2, &self.b2, beta)?;
        let e1 = p1.sub(&v1)?;
        let h1_n2 = (h1.sqr()?.sum_keepdim(D::Minus1)? + 0.5)?;
        let ne1 = e1.broadcast_div(&h1_n2)?;
        let inv_h1 = 1.0 / (half as f64);

        let g_w2_probe = (h1.transpose(2, 3)?.contiguous()?.matmul(&ne1)? * inv_h1)?;
        let d_h1 = ne1.matmul(&self.w2.transpose(2, 3)?.contiguous()?)?;
        let d_z1 = d_h1.mul(&sparse_softplus_grad(&z1, beta)?)?;
        let g_w1_probe = (k1.transpose(2, 3)?.contiguous()?.matmul(&d_z1)? * inv_h1)?;
        let g_b1_probe = (d_z1.sum_keepdim(2)? * inv_h1)?;

        let probe_lr = (f64::from(self.config.inner_lr) * 1.5).max(1.2);
        let w1_probe = self.w1.sub(&(&g_w1_probe * (probe_lr * 0.15))?)?;
        let b1_probe = self.b1.sub(&(&g_b1_probe * (probe_lr * 0.05))?)?;
        let w2_probe = self.w2.sub(&(&g_w2_probe * probe_lr)?)?;

        let (p2_after, _, _) =
            Self::mlp_forward(&k2, &w1_probe, &b1_probe, &w2_probe, &self.b2, beta)?;
        let mse2_after = p2_after
            .sub(&v2)?
            .sqr()?
            .mean_all()?
            .to_device(&Device::Cpu)?
            .to_scalar::<f32>()?;

        let delta_gen = (mse2_before - mse2_after) / (mse2_before + 1e-6);
        self.last_delta_gen = delta_gen;

        if delta_gen < self.config.kai_tau_gen {
            self.evictions_rejected_kai = self.evictions_rejected_kai.saturating_add(1);
            self.last_delta_l2 = 0.0;
            return Ok(KaiConsolidationDecision {
                chunk_tokens: e_len,
                pre_update_rms: pre_rms,
                mse_half2_before: mse2_before,
                mse_half2_after: mse2_after,
                delta_gen,
                accepted: false,
                short_circuited_surprise: false,
                delta_l2: 0.0,
            });
        }

        // Stage 3: Accepted structured chunk -> sparse softplus(6z)/6 + NLMS fast-weight absorption!
        let mut w1 = self.w1.clone();
        let mut b1 = self.b1.clone();
        let mut w2 = self.w2.clone();
        let inv_all = 1.0 / (n_pairs as f64);
        let steps = self.config.inner_steps.max(1);
        let base_lr = f64::from(self.config.inner_lr);

        let theta_t = match &weights.theta_logit {
            Some(tl) => Some((sigmoid_op(tl)?.unsqueeze(0)? * base_lr)?),
            None => None,
        };
        let alpha_t = match &weights.alpha_logit {
            Some(al) => Some((sigmoid_op(al)?.unsqueeze(0)? * 0.05)?),
            None => None,
        };

        for step_idx in 0..steps {
            let (p, z, h) = Self::mlp_forward(&k_all, &w1, &b1, &w2, &self.b2, beta)?;
            let e = p.sub(&v_all)?;
            let hn2 = (h.sqr()?.sum_keepdim(D::Minus1)? + 0.5)?;
            let ne = e.broadcast_div(&hn2)?;

            let g_w2 = (h.transpose(2, 3)?.contiguous()?.matmul(&ne)? * inv_all)?;
            let d_h = ne.matmul(&w2.transpose(2, 3)?.contiguous()?)?;
            let d_z = d_h.mul(&sparse_softplus_grad(&z, beta)?)?;
            let g_w1 = (k_all.transpose(2, 3)?.contiguous()?.matmul(&d_z)? * inv_all)?;
            let g_b1 = (d_z.sum_keepdim(2)? * inv_all)?;

            // Gentle soft gradient-norm safeguard prevents blow-up on adversarial inputs.
            let gn_sq = g_w1
                .sqr()?
                .sum_keepdim(3)?
                .sum_keepdim(2)?
                .add(&g_w2.sqr()?.sum_keepdim(3)?.sum_keepdim(2)?)?
                .add(&g_b1.sqr()?.sum_keepdim(3)?.sum_keepdim(2)?)?;
            let gnorm = (gn_sq + 1e-8)?.sqrt()?;
            let clip = (4.0 / (&gnorm + 4.0)?)?;

            let (dw1, db1, dw2) = match &theta_t {
                Some(lr_h) => {
                    let eff = lr_h.broadcast_mul(&clip)?;
                    (
                        g_w1.broadcast_mul(&(&eff * 0.15)?)?,
                        g_b1.broadcast_mul(&(&eff * 0.05)?)?,
                        g_w2.broadcast_mul(&eff)?,
                    )
                }
                None => {
                    let eff = (&clip * base_lr)?;
                    (
                        g_w1.broadcast_mul(&(&eff * 0.15)?)?,
                        g_b1.broadcast_mul(&(&eff * 0.05)?)?,
                        g_w2.broadcast_mul(&eff)?,
                    )
                }
            };

            if step_idx == 0 {
                if let Some(ref a) = alpha_t {
                    let d_w1 = (1.0 - (a * 0.10)?)?;
                    let d_b1 = (1.0 - (a * 0.05)?)?;
                    let d_w2 = (1.0 - a)?;
                    w1 = w1.broadcast_mul(&d_w1)?.sub(&dw1)?;
                    b1 = b1.broadcast_mul(&d_b1)?.sub(&db1)?;
                    w2 = w2.broadcast_mul(&d_w2)?.sub(&dw2)?;
                } else {
                    w1 = w1.sub(&dw1)?;
                    b1 = b1.sub(&db1)?;
                    w2 = w2.sub(&dw2)?;
                }
            } else {
                w1 = w1.sub(&dw1)?;
                b1 = b1.sub(&db1)?;
                w2 = w2.sub(&dw2)?;
            }
        }

        let d_w1_sq = w1
            .sub(&self.w1)?
            .sqr()?
            .sum_all()?
            .to_device(&Device::Cpu)?
            .to_scalar::<f32>()?;
        let d_b1_sq = b1
            .sub(&self.b1)?
            .sqr()?
            .sum_all()?
            .to_device(&Device::Cpu)?
            .to_scalar::<f32>()?;
        let d_w2_sq = w2
            .sub(&self.w2)?
            .sqr()?
            .sum_all()?
            .to_device(&Device::Cpu)?
            .to_scalar::<f32>()?;
        let delta_l2 = (d_w1_sq + d_b1_sq + d_w2_sq).max(0.0).sqrt();

        self.w1 = w1;
        self.b1 = b1;
        self.w2 = w2;
        self.evictions_accepted = self.evictions_accepted.saturating_add(1);
        self.tokens_absorbed = self.tokens_absorbed.saturating_add(e_len as u64);
        self.last_delta_l2 = delta_l2;

        Ok(KaiConsolidationDecision {
            chunk_tokens: e_len,
            pre_update_rms: pre_rms,
            mse_half2_before: mse2_before,
            mse_half2_after: mse2_after,
            delta_gen,
            accepted: true,
            short_circuited_surprise: false,
            delta_l2,
        })
    }

    /// Raw un-gated TTT-MLP associative prediction in hidden space (`[B, S, D]`, F32).
    pub fn raw_ttt_predict(
        &self,
        weights: &Zen8TttLayerWeights,
        u: &Tensor,
    ) -> Result<Tensor> {
        let (b, s, _) = u.dims3()?;
        let q = weights.project_q(u)?;
        let beta = f64::from(self.config.sparse_beta);
        let (y_heads, _, _) =
            Self::mlp_forward(&q, &self.w1, &self.b1, &self.w2, &self.b2, beta)?;
        let y_cat = y_heads
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, s, weights.num_heads * weights.head_dim))?;
        linear_last(&y_cat, &weights.w_o, None)
    }

    /// Query-conditioned RMS-bounded TTT-MLP readout residual to add to QSA attention output:
    ///
    /// ```text
    /// y_bounded = y_raw / sqrt(mean(y_raw^2) + 0.25)
    /// gamma_ttt(q) = sigmoid(W_g * rms_norm(u) + b_g + w_r * ||y_raw||_rms) * max_gate * tanh(gamma_ttt)
    /// delta_y = y_bounded * gamma_ttt(q)
    /// ```
    ///
    /// When `weights.gamma_ttt == 0.0`, `delta_y` is bit-exact `0.0` everywhere!
    pub fn readout(
        &self,
        weights: &Zen8TttLayerWeights,
        u: &Tensor,
    ) -> Result<(Tensor, f32)> {
        let orig_dtype = u.dtype();
        let x32 = if orig_dtype == DType::F32 {
            u.clone()
        } else {
            u.to_dtype(DType::F32)?
        };

        let y_raw = self.raw_ttt_predict(weights, &x32)?; // [B, S, D]
        let rms_sq = y_raw.sqr()?.mean_keepdim(D::Minus1)?; // [B, S, 1]
        let r_norm = (&rms_sq + 1e-6)?.sqrt()?; // [B, S, 1]
        let y_bounded = y_raw.broadcast_div(&(&rms_sq + 0.25)?.sqrt()?)?; // [B, S, D]

        let u_norm = rms_norm_bounded(&x32, 1e-5)?;
        let q_logit = linear_last(&u_norm, &weights.gate_w, Some(&weights.gate_b))?; // [B, S, 1]
        let gate_pre = q_logit.add(&r_norm.broadcast_mul(&weights.gate_r_weight)?)?;
        let scalar_gate = (tanh_op(&weights.gamma_ttt)? * f64::from(self.config.max_gate))?; // [1]
        let gamma_q = sigmoid_op(&gate_pre)?.broadcast_mul(&scalar_gate)?; // [B, S, 1]

        let delta_y = y_bounded.broadcast_mul(&gamma_q)?;
        let mean_gate = gamma_q
            .abs()?
            .mean_all()?
            .to_device(&Device::Cpu)?
            .to_scalar::<f32>()?;

        let out = if orig_dtype == DType::F32 {
            delta_y
        } else {
            delta_y.to_dtype(orig_dtype)?
        };
        Ok((out, mean_gate))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hanzo_ml::Device;

    fn max_abs_diff(a: &Tensor, b: &Tensor) -> Result<f32> {
        let a = a.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let b = b.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        assert_eq!(a.len(), b.len());
        Ok(a.iter()
            .zip(b.iter())
            .fold(0.0f32, |m, (x, y)| m.max((x - y).abs())))
    }

    fn cosine_sim(a: &Tensor, b: &Tensor) -> Result<f32> {
        let a = a.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let b = b.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let dot: f64 = a
            .iter()
            .zip(b.iter())
            .map(|(&x, &y)| f64::from(x) * f64::from(y))
            .sum();
        let na: f64 = a.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>().sqrt();
        let nb: f64 = b.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>().sqrt();
        Ok((dot / (na * nb).max(1e-12)) as f32)
    }

    #[test]
    fn zen8_ttt_kai_gate_accepts_structured_and_rejects_aleatoric() -> Result<()> {
        let dev = Device::Cpu;
        let hidden = 64usize;
        let cfg = Zen8TttConfig::zen8()
            .with_num_heads(4)
            .with_mem_head_dim(16)
            .with_mem_ff_dim(128)
            .with_kai_tau_gen(0.25)
            .with_kai_surprise_floor(0.05);
        let weights = Zen8TttLayerWeights::new_orthogonal(hidden, &cfg, &dev, 202603)?;
        let mut state = Zen8TttLayerState::new(&weights, cfg.clone(), 1)?;

        // Build a structured evicted chunk: a 4-token associative motif repeated 4x across 16 tokens
        // (Half 2 shares exact causal structure with Half 1 -> strong epistemic generalization).
        let mut rng = DetRng::new(9001);
        let motif_vals: Vec<f32> = (0..4 * hidden).map(|_| rng.normal_f32(1.0)).collect();
        let mut struct_vals = Vec::with_capacity(16 * hidden);
        for _ in 0..4 {
            struct_vals.extend_from_slice(&motif_vals);
        }
        let structured_chunk = Tensor::from_vec(struct_vals, (1, 16, hidden), &dev)?;

        // Build an i.i.d. aleatoric random noise chunk of identical shape & RMS scale.
        let noise_vals: Vec<f32> = (0..16 * hidden).map(|_| rng.normal_f32(1.0)).collect();
        let aleatoric_chunk = Tensor::from_vec(noise_vals, (1, 16, hidden), &dev)?;

        // 1. Aleatoric noise must be REJECTED by the unsupervised Kai gate with ZERO mutation!
        let snap_before_noise = state.snapshot()?;
        let dec_noise = state.consolidate_evicted_chunk(&weights, &aleatoric_chunk)?;
        println!(
            "[Zen8 Kai Gate] aleatoric: pre_rms={:.4} delta_gen={:.4} accepted={} delta_l2={:.6}",
            dec_noise.pre_update_rms, dec_noise.delta_gen, dec_noise.accepted, dec_noise.delta_l2
        );
        assert!(
            dec_noise.delta_gen < 0.1,
            "aleatoric chunk delta_gen ({}) should be < 0.1",
            dec_noise.delta_gen
        );
        assert!(!dec_noise.accepted, "aleatoric chunk must be rejected");
        assert_eq!(
            dec_noise.delta_l2, 0.0,
            "rejected aleatoric chunk must have delta_l2 == 0.0"
        );
        assert_eq!(max_abs_diff(&state.w1, &snap_before_noise.w1)?, 0.0);
        assert_eq!(max_abs_diff(&state.b1, &snap_before_noise.b1)?, 0.0);
        assert_eq!(max_abs_diff(&state.w2, &snap_before_noise.w2)?, 0.0);

        // 2. Structured evicted chunk must be ACCEPTED with Delta_gen > 0.3 & strongly recalled!
        let dec_struct = state.consolidate_evicted_chunk(&weights, &structured_chunk)?;
        println!(
            "[Zen8 Kai Gate] structured: pre_rms={:.4} delta_gen={:.4} accepted={} delta_l2={:.4}",
            dec_struct.pre_update_rms,
            dec_struct.delta_gen,
            dec_struct.accepted,
            dec_struct.delta_l2
        );
        assert!(
            dec_struct.delta_gen > 0.3,
            "structured chunk delta_gen ({}) must be > 0.3",
            dec_struct.delta_gen
        );
        assert!(dec_struct.accepted, "structured chunk must be accepted");
        assert!(dec_struct.delta_l2 > 0.0, "accepted chunk must mutate fast weights");

        // Verify recall of motif[0] -> motif[1] directly from absorbed fast weights!
        let q0 = Tensor::from_vec(motif_vals[..hidden].to_vec(), (1, 1, hidden), &dev)?;
        let target_v1 = Tensor::from_vec(motif_vals[hidden..2 * hidden].to_vec(), (1, 1, hidden), &dev)?;
        let pred_after = state.raw_ttt_predict(&weights, &q0)?;
        let fresh_state = Zen8TttLayerState::new(&weights, cfg, 1)?;
        let pred_before = fresh_state.raw_ttt_predict(&weights, &q0)?;
        let cos_before = cosine_sim(&pred_before, &target_v1)?;
        let cos_after = cosine_sim(&pred_after, &target_v1)?;
        println!(
            "[Zen8 Kai Gate] recall cosine(motif[0] -> motif[1]): before={cos_before:.4} after={cos_after:.4}"
        );
        assert!(
            cos_after > 0.85,
            "expected high recall cosine > 0.85 after consolidation, got {cos_after:.4}"
        );
        assert!(
            cos_after > cos_before + 0.5,
            "expected large recall gain over unabsorbed baseline ({cos_before:.4} -> {cos_after:.4})"
        );
        Ok(())
    }

    #[test]
    fn zen8_ttt_transactional_rollback_is_bit_exact() -> Result<()> {
        let dev = Device::Cpu;
        let hidden = 64usize;
        let cfg = Zen8TttConfig::zen8()
            .with_num_heads(4)
            .with_mem_head_dim(16)
            .with_mem_ff_dim(128);
        let weights = Zen8TttLayerWeights::new_orthogonal(hidden, &cfg, &dev, 777)?;
        let mut state = Zen8TttLayerState::new(&weights, cfg, 1)?;

        let snap = state.snapshot()?;

        // Feed a structured "poisoned" chunk that passes Kai gate and mutates fast weights.
        let mut rng = DetRng::new(4242);
        let poison_motif: Vec<f32> = (0..2 * hidden).map(|_| rng.normal_f32(1.0)).collect();
        let mut poison_chunk = Vec::with_capacity(16 * hidden);
        for _ in 0..8 {
            poison_chunk.extend_from_slice(&poison_motif);
        }
        let poison = Tensor::from_vec(poison_chunk, (1, 16, hidden), &dev)?;
        let dec = state.consolidate_evicted_chunk(&weights, &poison)?;
        assert!(dec.accepted && dec.delta_l2 > 0.0, "poison chunk must mutate state first");
        assert!(
            max_abs_diff(&state.w2, &snap.w2)? > 1e-4,
            "fast weights must visibly change before rollback"
        );

        // Rollback must restore EVERY fast weight tensor & counter bit-for-bit (`max_abs_diff == 0.0`).
        state.rollback(&snap)?;
        let d_w1 = max_abs_diff(&state.w1, &snap.w1)?;
        let d_b1 = max_abs_diff(&state.b1, &snap.b1)?;
        let d_w2 = max_abs_diff(&state.w2, &snap.w2)?;
        let d_b2 = max_abs_diff(&state.b2, &snap.b2)?;
        println!(
            "[Zen8 Rollback] post-rollback max_abs_diff: w1={d_w1:.3e} b1={d_b1:.3e} w2={d_w2:.3e} b2={d_b2:.3e}"
        );
        assert_eq!(d_w1, 0.0);
        assert_eq!(d_b1, 0.0);
        assert_eq!(d_w2, 0.0);
        assert_eq!(d_b2, 0.0);
        assert_eq!(state.evictions_seen, 0);
        assert_eq!(state.evictions_accepted, 0);
        assert_eq!(state.tokens_absorbed, 0);
        Ok(())
    }

    #[test]
    fn zen8_ttt_loads_real_overlay_safetensors_manifest() -> Result<()> {
        let dev = Device::Cpu;
        let hidden = 64usize;
        let qsa_layers = [3usize, 7, 11];
        let cfg = Zen8TttConfig::zen8()
            .with_num_heads(4)
            .with_mem_head_dim(16)
            .with_mem_ff_dim(128);
        let overlay = Zen8TttOverlay::new_orthogonal_for_layers(&qsa_layers, hidden, &cfg, &dev)?;

        let tmp_dir = std::env::temp_dir();
        let pid = std::process::id();

        // 1. Canonical `model.layers.{L}.zen8_ttt.*` safetensors manifest round-trip
        let path_native = tmp_dir.join(format!("zen8_satori_v1_overlay_native_{pid}.safetensors"));
        overlay.save_safetensors(&path_native, false)?;
        let loaded_native = Zen8TttOverlay::from_safetensors(&path_native, &dev)?;
        let _ = std::fs::remove_file(&path_native);

        assert_eq!(loaded_native.layer_ids(), qsa_layers.to_vec());
        assert_eq!(loaded_native.schema, "model.layers.zen8_ttt");
        assert_eq!(loaded_native.total_params(), overlay.total_params());
        for &lid in &qsa_layers {
            let orig = overlay.layers.get(&lid).unwrap();
            let got = loaded_native.layers.get(&lid).unwrap();
            assert_eq!(got.w_q.dims(), orig.w_q.dims());
            assert_eq!(got.w1_init.dims(), orig.w1_init.dims());
            assert_eq!(got.b1_init.dims(), orig.b1_init.dims());
            assert_eq!(got.w2_init.dims(), orig.w2_init.dims());
            assert_eq!(got.gate_w.dims(), orig.gate_w.dims());
            assert_eq!(got.gamma_ttt.dims(), orig.gamma_ttt.dims());
            assert_eq!(max_abs_diff(&got.w_q, &orig.w_q)?, 0.0);
            assert_eq!(max_abs_diff(&got.w1_init, &orig.w1_init)?, 0.0);
            assert_eq!(max_abs_diff(&got.gamma_ttt, &orig.gamma_ttt)?, 0.0);
        }

        // 2. Real `17acc68` `zen8_satori.layers.{L}.ttt_*` safetensors manifest round-trip
        let path_satori = tmp_dir.join(format!("zen8_satori_v1_overlay_satori_{pid}.safetensors"));
        overlay.save_safetensors(&path_satori, true)?;
        let loaded_satori = Zen8TttOverlay::from_safetensors(&path_satori, &dev)?;
        let _ = std::fs::remove_file(&path_satori);

        assert_eq!(loaded_satori.layer_ids(), qsa_layers.to_vec());
        assert_eq!(loaded_satori.schema, "zen8_satori.layers");
        assert_eq!(loaded_satori.total_params(), overlay.total_params());
        for &lid in &qsa_layers {
            let orig = overlay.layers.get(&lid).unwrap();
            let got = loaded_satori.layers.get(&lid).unwrap();
            assert_eq!(max_abs_diff(&got.w_o, &orig.w_o)?, 0.0);
            assert_eq!(max_abs_diff(&got.w2_init, &orig.w2_init)?, 0.0);
            assert_eq!(max_abs_diff(&got.gate_r_weight, &orig.gate_r_weight)?, 0.0);
        }

        println!(
            "[Zen8 Overlay Loader] verified BOTH schemas (model.layers.{{L}}.zen8_ttt.* & zen8_satori.layers.{{L}}.ttt_*) across layers={:?} total_params={} max_abs_diff=0.0",
            qsa_layers,
            loaded_native.total_params()
        );
        Ok(())
    }

    #[test]
    fn zen8_ttt_config_defaults_off_and_parses_toml() -> Result<()> {
        let def = Zen8TttConfig::default();
        assert!(!def.enabled, "Zen8TttConfig must default OFF");
        assert_eq!(def.mem_ff_dim, 128);
        assert!((def.kai_tau_gen - 0.25).abs() < 1e-6);
        assert!((def.kai_surprise_floor - 0.05).abs() < 1e-6);

        let parsed = Zen8TttConfig::from_toml_str(
            "enabled = true\nmem_ff_dim = 256\nkai_tau_gen = 0.3\nkai_surprise_floor = 0.08\ninner_lr = 0.9\nmax_gate = 2.5\noverlay_path = \"/tmp/zen8_satori_v1_overlay.safetensors\"\n",
        )
        .map_err(hanzo_ml::Error::msg)?;
        assert!(parsed.enabled);
        assert_eq!(parsed.mem_ff_dim, 256);
        assert!((parsed.kai_tau_gen - 0.3).abs() < 1e-6);
        assert!((parsed.kai_surprise_floor - 0.08).abs() < 1e-6);
        assert!((parsed.inner_lr - 0.9).abs() < 1e-6);
        assert!((parsed.max_gate - 2.5).abs() < 1e-6);
        assert_eq!(
            parsed.overlay_path.as_deref(),
            Some(Path::new("/tmp/zen8_satori_v1_overlay.safetensors"))
        );
        Ok(())
    }
}
