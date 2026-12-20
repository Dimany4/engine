//! MVCC immutable [`LatentState`] snapshots and transactional [`FastWeightState`]
//! for causal test-time adaptation (`TTTLinear` and `TTTMLP`).
//!
//! Provides two composable runtime primitives:
//!
//! 1. **[`LatentState`]**: An immutable, versioned MVCC snapshot handle holding
//!    `obs`, `goal`, `state`, and `uncertainty` latent vectors in copy-on-write
//!    `Arc<[f32]>` storage. Cross-turn recurrence and speculative branching share
//!    unchanged buffers in `O(1)` time without text serialization or mutable aliasing.
//! 2. **[`FastWeightState`]**: Transactional fast weights strictly isolated from
//!    frozen foundation parameters (identified by `foundation_digest: [u8; 32]`).
//!    Supports both [`FastWeightKind::TTTLinear`] and 2-layer residual
//!    [`FastWeightKind::TTTMLP`] with LayerNorm, executing strict causal updates
//!    (`predict -> observe -> surprise_gate -> update`), `O(1)` copy-on-write
//!    [`FastWeightState::snapshot`] / [`FastWeightState::commit`] /
//!    [`FastWeightState::rollback`], and strictly `O(1)` bounded [`FastWeightState::state_bytes`].

use std::collections::BTreeMap;
use std::sync::Arc;

use sha2::{Digest, Sha256};

const LAYER_NORM_EPS: f64 = 1e-6;
const SILU_CLAMP: f64 = 40.0;

/// Errors returned by [`LatentState`] and [`FastWeightState`] operations.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum LatentStateError {
    #[error("dimension mismatch for {field}: expected {expected}, got {actual}")]
    DimensionMismatch {
        field: &'static str,
        expected: usize,
        actual: usize,
    },

    #[error("invalid configuration: {0}")]
    InvalidConfig(String),

    #[error("non-finite value encountered in {field}")]
    NonFinite { field: &'static str },

    #[error("foundation digest mismatch: snapshot belongs to a different foundation model")]
    FoundationDigestMismatch,

    #[error("fast-weight architecture mismatch: expected {expected:?}, got {actual:?}")]
    ArchitectureMismatch {
        expected: FastWeightKind,
        actual: FastWeightKind,
    },

    #[error("transaction error: {0}")]
    Transaction(String),
}

fn validate_finite(slice: &[f32], field: &'static str) -> Result<(), LatentStateError> {
    if slice.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(LatentStateError::NonFinite { field })
    }
}

fn validate_non_empty_finite(slice: &[f32], field: &'static str) -> Result<(), LatentStateError> {
    if slice.is_empty() {
        return Err(LatentStateError::InvalidConfig(format!(
            "{field} must be non-empty"
        )));
    }
    validate_finite(slice, field)
}

#[inline]
fn usize_to_f64(n: usize) -> f64 {
    // Dimensions are bounded well below 2^53; cast via u32 when possible or saturating fallback.
    u32::try_from(n).map_or_else(
        |_| {
            // Exact for any realistic tensor dimension <= 2^53.
            let hi = (n >> 32) as u32;
            let lo = (n & 0xFFFF_FFFF) as u32;
            f64::from(hi) * 4_294_967_296.0 + f64::from(lo)
        },
        f64::from,
    )
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
fn f64_to_f32(v: f64) -> f32 {
    v as f32
}

#[inline]
fn hash_f32_slice(hasher: &mut Sha256, data: &[f32]) {
    let len_u64 = u64::try_from(data.len()).unwrap_or(u64::MAX);
    hasher.update(len_u64.to_le_bytes());
    for &v in data {
        hasher.update(v.to_bits().to_le_bytes());
    }
}

// ================================================================================================
// 1. MVCC Immutable LatentState
// ================================================================================================

/// Immutable, versioned MVCC snapshot handle for cross-turn latent recurrence.
///
/// Cloning or branching a [`LatentState`] performs only `O(1)` atomic reference-count
/// increments on its underlying `Arc<[f32]>` buffers. Any transition via
/// [`LatentState::advance`] creates a new version while sharing untouched buffers
/// with its parent snapshot, eliminating text serialization and mutable aliasing.
#[derive(Clone, Debug, PartialEq)]
pub struct LatentState {
    version: u64,
    parent_version: Option<u64>,
    step: u64,
    obs: Arc<[f32]>,
    goal: Arc<[f32]>,
    state: Arc<[f32]>,
    uncertainty: Arc<[f32]>,
}

impl LatentState {
    /// Construct an initial (`version = 0, step = 0`) immutable latent state snapshot.
    pub fn new(
        obs: Vec<f32>,
        goal: Vec<f32>,
        state: Vec<f32>,
        uncertainty: Vec<f32>,
    ) -> Result<Self, LatentStateError> {
        validate_non_empty_finite(&obs, "obs")?;
        validate_non_empty_finite(&goal, "goal")?;
        validate_non_empty_finite(&state, "state")?;
        validate_non_empty_finite(&uncertainty, "uncertainty")?;
        Ok(Self {
            version: 0,
            parent_version: None,
            step: 0,
            obs: Arc::from(obs),
            goal: Arc::from(goal),
            state: Arc::from(state),
            uncertainty: Arc::from(uncertainty),
        })
    }

    /// Construct a zero-initialized latent state snapshot with the specified dimensions.
    pub fn zeros(
        obs_dim: usize,
        goal_dim: usize,
        state_dim: usize,
        uncertainty_dim: usize,
    ) -> Result<Self, LatentStateError> {
        Self::new(
            vec![0.0; obs_dim],
            vec![0.0; goal_dim],
            vec![0.0; state_dim],
            vec![0.0; uncertainty_dim],
        )
    }

    /// Monotonic MVCC snapshot version (`0` at genesis).
    #[inline]
    pub const fn version(&self) -> u64 {
        self.version
    }

    /// Version of the snapshot this state branched or advanced from, if any.
    #[inline]
    pub const fn parent_version(&self) -> Option<u64> {
        self.parent_version
    }

    /// Logical recurrence step counter (`0` at genesis).
    #[inline]
    pub const fn step(&self) -> u64 {
        self.step
    }

    /// Current observation latent vector.
    #[inline]
    pub fn obs(&self) -> &[f32] {
        &self.obs
    }

    /// Current goal latent vector.
    #[inline]
    pub fn goal(&self) -> &[f32] {
        &self.goal
    }

    /// Current recurrent hidden state vector.
    #[inline]
    pub fn state(&self) -> &[f32] {
        &self.state
    }

    /// Current epistemic / aleatoric uncertainty vector.
    #[inline]
    pub fn uncertainty(&self) -> &[f32] {
        &self.uncertainty
    }

    /// Produce an `O(1)` copy-on-write branch handle sharing all underlying buffers.
    ///
    /// Both the original snapshot and the returned branch remain immutable; advancing
    /// either one produces independent descendant versions without mutating the other.
    #[inline]
    pub fn branch(&self) -> Self {
        self.clone()
    }

    /// Advance this snapshot by one step, replacing only the provided fields and
    /// sharing all `None` fields via `O(1)` `Arc` clones.
    pub fn advance(
        &self,
        next_obs: Option<Vec<f32>>,
        next_goal: Option<Vec<f32>>,
        next_state: Option<Vec<f32>>,
        next_uncertainty: Option<Vec<f32>>,
    ) -> Result<Self, LatentStateError> {
        let obs = match next_obs {
            Some(v) => {
                if v.len() != self.obs.len() {
                    return Err(LatentStateError::DimensionMismatch {
                        field: "obs",
                        expected: self.obs.len(),
                        actual: v.len(),
                    });
                }
                validate_finite(&v, "obs")?;
                Arc::from(v)
            }
            None => Arc::clone(&self.obs),
        };
        let goal = match next_goal {
            Some(v) => {
                if v.len() != self.goal.len() {
                    return Err(LatentStateError::DimensionMismatch {
                        field: "goal",
                        expected: self.goal.len(),
                        actual: v.len(),
                    });
                }
                validate_finite(&v, "goal")?;
                Arc::from(v)
            }
            None => Arc::clone(&self.goal),
        };
        let state = match next_state {
            Some(v) => {
                if v.len() != self.state.len() {
                    return Err(LatentStateError::DimensionMismatch {
                        field: "state",
                        expected: self.state.len(),
                        actual: v.len(),
                    });
                }
                validate_finite(&v, "state")?;
                Arc::from(v)
            }
            None => Arc::clone(&self.state),
        };
        let uncertainty = match next_uncertainty {
            Some(v) => {
                if v.len() != self.uncertainty.len() {
                    return Err(LatentStateError::DimensionMismatch {
                        field: "uncertainty",
                        expected: self.uncertainty.len(),
                        actual: v.len(),
                    });
                }
                validate_finite(&v, "uncertainty")?;
                Arc::from(v)
            }
            None => Arc::clone(&self.uncertainty),
        };

        Ok(Self {
            version: self.version.saturating_add(1),
            parent_version: Some(self.version),
            step: self.step.saturating_add(1),
            obs,
            goal,
            state,
            uncertainty,
        })
    }

    /// Returns `(obs_shared, goal_shared, state_shared, uncertainty_shared)` indicating
    /// which underlying `Arc<[f32]>` buffers are pointer-shared with `other`.
    pub fn shared_buffers(&self, other: &Self) -> (bool, bool, bool, bool) {
        (
            Arc::ptr_eq(&self.obs, &other.obs),
            Arc::ptr_eq(&self.goal, &other.goal),
            Arc::ptr_eq(&self.state, &other.state),
            Arc::ptr_eq(&self.uncertainty, &other.uncertainty),
        )
    }

    /// Exact byte size of this snapshot's latent payload and header metadata.
    pub fn state_bytes(&self) -> usize {
        let elems = self.obs.len() + self.goal.len() + self.state.len() + self.uncertainty.len();
        std::mem::size_of::<Self>() + elems * std::mem::size_of::<f32>()
    }

    /// Deterministic SHA-256 content digest over version, step, and all latent vectors.
    pub fn digest(&self) -> [u8; 32] {
        let mut hasher = Sha256::new();
        hasher.update(b"hanzo.latent_state.v1");
        hasher.update(self.version.to_le_bytes());
        hasher.update(self.step.to_le_bytes());
        hash_f32_slice(&mut hasher, &self.obs);
        hash_f32_slice(&mut hasher, &self.goal);
        hash_f32_slice(&mut hasher, &self.state);
        hash_f32_slice(&mut hasher, &self.uncertainty);
        hasher.finalize().into()
    }
}

/// Lightweight MVCC snapshot history index for [`LatentState`] handles.
#[derive(Clone, Debug)]
pub struct LatentStateHistory {
    snapshots: BTreeMap<u64, LatentState>,
    head_version: u64,
}

impl LatentStateHistory {
    /// Initialize a history anchored at `genesis`.
    pub fn new(genesis: LatentState) -> Self {
        let v = genesis.version();
        let mut snapshots = BTreeMap::new();
        snapshots.insert(v, genesis);
        Self {
            snapshots,
            head_version: v,
        }
    }

    /// Record a new immutable snapshot and advance HEAD to its version.
    pub fn record(&mut self, state: LatentState) -> u64 {
        let v = state.version();
        self.snapshots.insert(v, state);
        self.head_version = v;
        v
    }

    /// Current HEAD snapshot.
    pub fn head(&self) -> &LatentState {
        self.snapshots
            .get(&self.head_version)
            .expect("LatentStateHistory always contains head_version")
    }

    /// Retrieve any retained snapshot version in `O(log V)`.
    pub fn get(&self, version: u64) -> Option<&LatentState> {
        self.snapshots.get(&version)
    }

    /// Number of retained snapshot versions.
    pub fn len(&self) -> usize {
        self.snapshots.len()
    }

    /// Returns `true` if no snapshots are retained (always `false` after construction).
    pub fn is_empty(&self) -> bool {
        self.snapshots.is_empty()
    }
}

// ================================================================================================
// 2. Transactional FastWeightState (TTTLinear & TTTMLP)
// ================================================================================================

/// Inner test-time fast-weight parameterization.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FastWeightKind {
    /// Single linear residual projection + LayerNorm: `f(z) = z + LN(W1 * z + b1)`.
    TTTLinear,
    /// Two-layer residual MLP (SiLU) + LayerNorm: `f(z) = z + LN(W2 * SiLU(W1 * z + b1) + b2)`.
    TTTMLP,
}

/// Configuration for [`FastWeightState`].
#[derive(Clone, Debug, PartialEq)]
pub struct FastWeightConfig {
    /// Fast-weight architecture (`TTTLinear` or `TTTMLP`).
    pub kind: FastWeightKind,
    /// Input and output latent dimension `D`.
    pub dim: usize,
    /// Hidden dimension `H` for `TTTMLP` (ignored for `TTTLinear`, where effective width is `dim`).
    pub hidden_dim: usize,
    /// Base gradient-descent step size before surprise gating.
    pub base_lr: f32,
    /// Optional L2 weight decay applied to `W1`/`W2` during updates.
    pub weight_decay: f32,
    /// Surprise sigmoid steepness (`0.0` disables gating, returning constant `1.0`).
    pub surprise_gate_beta: f32,
    /// Surprise midpoint/threshold for sigmoid gating.
    pub surprise_threshold: f32,
    /// EMA decay for running surprise baseline tracking (`[0, 1)`).
    pub surprise_ema_decay: f32,
    /// Global L2 gradient-norm clip bound (`0.0` disables clipping).
    pub grad_clip_norm: f32,
    /// Per-tensor Frobenius/L2 norm cap (`0.0` disables norm capping).
    pub max_weight_norm: f32,
    /// Deterministic PRNG seed for initial fast-weight values.
    pub seed: u64,
}

impl FastWeightConfig {
    /// Default configuration for `TTTLinear` at dimension `dim`.
    pub fn linear(dim: usize) -> Self {
        Self {
            kind: FastWeightKind::TTTLinear,
            dim,
            hidden_dim: dim,
            base_lr: 0.15,
            weight_decay: 1e-4,
            surprise_gate_beta: 4.0,
            surprise_threshold: 0.05,
            surprise_ema_decay: 0.95,
            grad_clip_norm: 10.0,
            max_weight_norm: 64.0,
            seed: 0x4841_4E5A_4F54_5431,
        }
    }

    /// Default configuration for 2-layer residual `TTTMLP` at `(dim, hidden_dim)`.
    pub fn mlp(dim: usize, hidden_dim: usize) -> Self {
        Self {
            kind: FastWeightKind::TTTMLP,
            dim,
            hidden_dim,
            base_lr: 0.15,
            weight_decay: 1e-4,
            surprise_gate_beta: 4.0,
            surprise_threshold: 0.05,
            surprise_ema_decay: 0.95,
            grad_clip_norm: 10.0,
            max_weight_norm: 64.0,
            seed: 0x4841_4E5A_4F54_5432,
        }
    }

    fn validate(&self) -> Result<(), LatentStateError> {
        if self.dim == 0 {
            return Err(LatentStateError::InvalidConfig("dim must be > 0".into()));
        }
        if self.kind == FastWeightKind::TTTMLP && self.hidden_dim == 0 {
            return Err(LatentStateError::InvalidConfig(
                "hidden_dim must be > 0 for TTTMLP".into(),
            ));
        }
        if !self.base_lr.is_finite() || self.base_lr < 0.0 {
            return Err(LatentStateError::InvalidConfig(
                "base_lr must be finite and >= 0".into(),
            ));
        }
        if !self.weight_decay.is_finite() || self.weight_decay < 0.0 {
            return Err(LatentStateError::InvalidConfig(
                "weight_decay must be finite and >= 0".into(),
            ));
        }
        if !self.surprise_gate_beta.is_finite() || self.surprise_gate_beta < 0.0 {
            return Err(LatentStateError::InvalidConfig(
                "surprise_gate_beta must be finite and >= 0".into(),
            ));
        }
        if !self.surprise_threshold.is_finite() || self.surprise_threshold < 0.0 {
            return Err(LatentStateError::InvalidConfig(
                "surprise_threshold must be finite and >= 0".into(),
            ));
        }
        if !self.surprise_ema_decay.is_finite()
            || !(0.0..1.0).contains(&self.surprise_ema_decay)
        {
            return Err(LatentStateError::InvalidConfig(
                "surprise_ema_decay must be in [0, 1)".into(),
            ));
        }
        if !self.grad_clip_norm.is_finite() || self.grad_clip_norm < 0.0 {
            return Err(LatentStateError::InvalidConfig(
                "grad_clip_norm must be finite and >= 0".into(),
            ));
        }
        if !self.max_weight_norm.is_finite() || self.max_weight_norm < 0.0 {
            return Err(LatentStateError::InvalidConfig(
                "max_weight_norm must be finite and >= 0".into(),
            ));
        }
        Ok(())
    }
}

/// Result of a causal read-only observation (`predict -> observe`) before any weight update.
#[derive(Clone, Debug, PartialEq)]
pub struct FastWeightObservation {
    /// Causal prediction `f_theta(z)` produced before observing `target`.
    pub prediction: Vec<f32>,
    /// Mean squared prediction error `mean((pred - target)^2)`.
    pub mse: f32,
    /// Scalar surprise `sqrt(mse)` used by [`FastWeightState::surprise_gate`].
    pub surprise: f32,
}

/// Telemetry emitted by one causal [`FastWeightState::update`] step.
#[derive(Clone, Debug, PartialEq)]
pub struct FastWeightUpdateReport {
    /// Post-update step count.
    pub step: u64,
    /// Post-update fast-weight version.
    pub version: u64,
    /// Pre-update causal prediction `f_theta(z)`.
    pub prediction: Vec<f32>,
    /// Pre-update causal MSE.
    pub mse: f32,
    /// Pre-update scalar surprise `sqrt(mse)`.
    pub surprise: f32,
    /// Surprise gate value in `[0, 1]`.
    pub gate: f32,
    /// Effective learning rate `base_lr * gate`.
    pub effective_lr: f32,
    /// Global L2 norm of the gradient vector before clipping.
    pub grad_norm: f32,
}

/// Copy-on-write parameter storage for fast weights.
#[derive(Clone, Debug, PartialEq)]
struct FastWeightParams {
    /// `TTTLinear`: `[D, D]`; `TTTMLP`: `[H, D]`.
    w1: Arc<Vec<f32>>,
    /// `TTTLinear`: `[D]`; `TTTMLP`: `[H]`.
    b1: Arc<Vec<f32>>,
    /// `TTTLinear`: empty; `TTTMLP`: `[D, H]`.
    w2: Arc<Vec<f32>>,
    /// `TTTLinear`: empty; `TTTMLP`: `[D]`.
    b2: Arc<Vec<f32>>,
    /// LayerNorm scale `gamma`: `[D]`.
    ln_gamma: Arc<Vec<f32>>,
    /// LayerNorm shift `beta`: `[D]`.
    ln_beta: Arc<Vec<f32>>,
}

impl FastWeightParams {
    fn param_bytes(&self) -> usize {
        let elems = self.w1.len()
            + self.b1.len()
            + self.w2.len()
            + self.b2.len()
            + self.ln_gamma.len()
            + self.ln_beta.len();
        elems * std::mem::size_of::<f32>()
    }
}

/// Immutable, `O(1)` copy-on-write snapshot of [`FastWeightState`].
#[derive(Clone, Debug, PartialEq)]
pub struct FastWeightSnapshot {
    foundation_digest: [u8; 32],
    kind: FastWeightKind,
    dim: usize,
    hidden_dim: usize,
    version: u64,
    step: u64,
    surprise_ema: f64,
    params: FastWeightParams,
}

impl FastWeightSnapshot {
    /// Immutable foundation model digest this snapshot is bound to.
    #[inline]
    pub const fn foundation_digest(&self) -> [u8; 32] {
        self.foundation_digest
    }

    /// Snapshot fast-weight version.
    #[inline]
    pub const fn version(&self) -> u64 {
        self.version
    }

    /// Snapshot update step count.
    #[inline]
    pub const fn step(&self) -> u64 {
        self.step
    }

    /// Deterministic SHA-256 digest of all weights and counters in this snapshot.
    pub fn digest(&self) -> [u8; 32] {
        params_digest(
            &self.foundation_digest,
            self.kind,
            self.dim,
            self.hidden_dim,
            self.version,
            self.step,
            self.surprise_ema,
            &self.params,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn params_digest(
    foundation_digest: &[u8; 32],
    kind: FastWeightKind,
    dim: usize,
    hidden_dim: usize,
    version: u64,
    step: u64,
    surprise_ema: f64,
    params: &FastWeightParams,
) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(b"hanzo.fast_weights.v1");
    hasher.update(foundation_digest);
    let kind_tag: u8 = match kind {
        FastWeightKind::TTTLinear => 1,
        FastWeightKind::TTTMLP => 2,
    };
    hasher.update([kind_tag]);
    hasher.update(u64::try_from(dim).unwrap_or(u64::MAX).to_le_bytes());
    hasher.update(u64::try_from(hidden_dim).unwrap_or(u64::MAX).to_le_bytes());
    hasher.update(version.to_le_bytes());
    hasher.update(step.to_le_bytes());
    hasher.update(surprise_ema.to_bits().to_le_bytes());
    hash_f32_slice(&mut hasher, &params.w1);
    hash_f32_slice(&mut hasher, &params.b1);
    hash_f32_slice(&mut hasher, &params.w2);
    hash_f32_slice(&mut hasher, &params.b2);
    hash_f32_slice(&mut hasher, &params.ln_gamma);
    hash_f32_slice(&mut hasher, &params.ln_beta);
    hasher.finalize().into()
}

fn splitmix64_next(state: &mut u64) -> f64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    // Use top 53 bits for exact uniform f64 in [-1, 1).
    let mantissa = z >> 11;
    let hi = (mantissa >> 32) as u32;
    let lo = (mantissa & 0xFFFF_FFFF) as u32;
    let u = (f64::from(hi) * 4_294_967_296.0 + f64::from(lo)) / 9_007_199_254_740_992.0;
    u * 2.0 - 1.0
}

fn init_vec(len: usize, scale: f64, rng: &mut u64) -> Vec<f32> {
    (0..len)
        .map(|_| f64_to_f32(splitmix64_next(rng) * scale))
        .collect()
}

#[inline]
fn sigmoid_f64(x: f64) -> f64 {
    let xc = x.clamp(-SILU_CLAMP, SILU_CLAMP);
    1.0 / (1.0 + (-xc).exp())
}

#[inline]
fn silu_and_deriv(x: f64) -> (f64, f64) {
    let s = sigmoid_f64(x);
    let y = x * s;
    let dy = s * (1.0 + x * (1.0 - s));
    (y, dy)
}

fn clamp_tensor_norm(weights: &mut [f32], max_norm: f64) {
    if max_norm <= 0.0 {
        return;
    }
    let norm_sq: f64 = weights.iter().map(|&w| f64::from(w) * f64::from(w)).sum();
    let norm = norm_sq.sqrt();
    if norm > max_norm && norm.is_finite() {
        let scale = max_norm / norm;
        for w in weights.iter_mut() {
            *w = f64_to_f32(f64::from(*w) * scale);
        }
    }
}

/// Transactional test-time fast-weight runtime state strictly separated from frozen
/// foundation weights (`foundation_digest`).
#[derive(Clone, Debug)]
pub struct FastWeightState {
    foundation_digest: [u8; 32],
    config: FastWeightConfig,
    version: u64,
    step: u64,
    surprise_ema: f64,
    params: FastWeightParams,
    active_tx: Option<FastWeightSnapshot>,
}

impl FastWeightState {
    /// Construct a new [`FastWeightState`] bound to an immutable foundation weight digest.
    pub fn new(
        foundation_digest: [u8; 32],
        config: FastWeightConfig,
    ) -> Result<Self, LatentStateError> {
        config.validate()?;
        let d = config.dim;
        let h = if config.kind == FastWeightKind::TTTMLP {
            config.hidden_dim
        } else {
            d
        };
        let mut rng = config.seed;

        let params = match config.kind {
            FastWeightKind::TTTLinear => {
                let scale1 = 0.05 / usize_to_f64(d).sqrt();
                FastWeightParams {
                    w1: Arc::new(init_vec(d * d, scale1, &mut rng)),
                    b1: Arc::new(vec![0.0; d]),
                    w2: Arc::new(Vec::new()),
                    b2: Arc::new(Vec::new()),
                    ln_gamma: Arc::new(vec![1.0; d]),
                    ln_beta: Arc::new(vec![0.0; d]),
                }
            }
            FastWeightKind::TTTMLP => {
                let scale1 = 0.5 / usize_to_f64(d).sqrt();
                let scale2 = 0.05 / usize_to_f64(h).sqrt();
                FastWeightParams {
                    w1: Arc::new(init_vec(h * d, scale1, &mut rng)),
                    b1: Arc::new(vec![0.0; h]),
                    w2: Arc::new(init_vec(d * h, scale2, &mut rng)),
                    b2: Arc::new(vec![0.0; d]),
                    ln_gamma: Arc::new(vec![1.0; d]),
                    ln_beta: Arc::new(vec![0.0; d]),
                }
            }
        };

        Ok(Self {
            foundation_digest,
            config,
            version: 0,
            step: 0,
            surprise_ema: 0.0,
            params,
            active_tx: None,
        })
    }

    /// Immutable SHA-256 digest of the frozen foundation weights this state is separated from.
    #[inline]
    pub const fn foundation_digest(&self) -> [u8; 32] {
        self.foundation_digest
    }

    /// Active configuration.
    #[inline]
    pub const fn config(&self) -> &FastWeightConfig {
        &self.config
    }

    /// Monotonic fast-weight version counter.
    #[inline]
    pub const fn version(&self) -> u64 {
        self.version
    }

    /// Number of applied causal updates.
    #[inline]
    pub const fn step(&self) -> u64 {
        self.step
    }

    /// Exponential moving average of observed surprise.
    #[inline]
    pub fn surprise_ema(&self) -> f32 {
        f64_to_f32(self.surprise_ema)
    }

    /// Returns `true` if a transaction is currently open.
    #[inline]
    pub const fn in_transaction(&self) -> bool {
        self.active_tx.is_some()
    }

    /// Deterministic SHA-256 digest over all fast weights and counters (bit-exact check).
    pub fn weights_digest(&self) -> [u8; 32] {
        params_digest(
            &self.foundation_digest,
            self.config.kind,
            self.config.dim,
            self.config.hidden_dim,
            self.version,
            self.step,
            self.surprise_ema,
            &self.params,
        )
    }

    /// Strictly `O(1)` memory footprint of the fast-weight state, independent of sequence
    /// length `T`.
    pub fn state_bytes(&self) -> usize {
        std::mem::size_of::<Self>() + self.params.param_bytes()
    }

    /// Capture an `O(1)` copy-on-write immutable snapshot of the current fast weights.
    pub fn snapshot(&self) -> FastWeightSnapshot {
        FastWeightSnapshot {
            foundation_digest: self.foundation_digest,
            kind: self.config.kind,
            dim: self.config.dim,
            hidden_dim: self.config.hidden_dim,
            version: self.version,
            step: self.step,
            surprise_ema: self.surprise_ema,
            params: self.params.clone(),
        }
    }

    /// Restore fast weights bit-identically from a previously captured [`FastWeightSnapshot`].
    ///
    /// Fails closed if `foundation_digest`, architecture kind, or dimensions do not match.
    pub fn restore(&mut self, snapshot: &FastWeightSnapshot) -> Result<(), LatentStateError> {
        if snapshot.foundation_digest != self.foundation_digest {
            return Err(LatentStateError::FoundationDigestMismatch);
        }
        if snapshot.kind != self.config.kind {
            return Err(LatentStateError::ArchitectureMismatch {
                expected: self.config.kind,
                actual: snapshot.kind,
            });
        }
        if snapshot.dim != self.config.dim {
            return Err(LatentStateError::DimensionMismatch {
                field: "dim",
                expected: self.config.dim,
                actual: snapshot.dim,
            });
        }
        if snapshot.kind == FastWeightKind::TTTMLP && snapshot.hidden_dim != self.config.hidden_dim
        {
            return Err(LatentStateError::DimensionMismatch {
                field: "hidden_dim",
                expected: self.config.hidden_dim,
                actual: snapshot.hidden_dim,
            });
        }
        self.version = snapshot.version;
        self.step = snapshot.step;
        self.surprise_ema = snapshot.surprise_ema;
        self.params = snapshot.params.clone();
        self.active_tx = None;
        Ok(())
    }

    /// Begin a transactional scope by capturing an `O(1)` CoW savepoint.
    pub fn begin_tx(&mut self) -> Result<u64, LatentStateError> {
        if self.active_tx.is_some() {
            return Err(LatentStateError::Transaction(
                "a transaction is already active".into(),
            ));
        }
        let snap = self.snapshot();
        let v = snap.version;
        self.active_tx = Some(snap);
        Ok(v)
    }

    /// Commit the active transaction, discarding the rollback savepoint and retaining
    /// all updates applied inside the transaction.
    pub fn commit(&mut self) -> Result<u64, LatentStateError> {
        if self.active_tx.take().is_none() {
            return Err(LatentStateError::Transaction(
                "no active transaction to commit".into(),
            ));
        }
        Ok(self.version)
    }

    /// Roll back the active transaction, restoring bit-identical weights, version,
    /// step counter, and surprise EMA from the transaction start savepoint.
    pub fn rollback(&mut self) -> Result<u64, LatentStateError> {
        let Some(snap) = self.active_tx.take() else {
            return Err(LatentStateError::Transaction(
                "no active transaction to roll back".into(),
            ));
        };
        self.restore(&snap)?;
        Ok(self.version)
    }

    /// Forward pass returning `(pred, pre_ln, ln_normed, ln_inv_std, mlp_pre_act, mlp_act)`.
    #[allow(clippy::type_complexity)]
    fn forward_cache(
        &self,
        z: &[f32],
    ) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>, f64, Vec<f64>, Vec<f64>), LatentStateError> {
        let d = self.config.dim;
        if z.len() != d {
            return Err(LatentStateError::DimensionMismatch {
                field: "z",
                expected: d,
                actual: z.len(),
            });
        }
        validate_finite(z, "z")?;

        let (pre_ln, mlp_pre_act, mlp_act) = match self.config.kind {
            FastWeightKind::TTTLinear => {
                let mut u = vec![0.0f64; d];
                for i in 0..d {
                    let row = i * d;
                    let mut acc = f64::from(self.params.b1[i]);
                    for j in 0..d {
                        acc += f64::from(self.params.w1[row + j]) * f64::from(z[j]);
                    }
                    u[i] = acc;
                }
                (u, Vec::new(), Vec::new())
            }
            FastWeightKind::TTTMLP => {
                let h = self.config.hidden_dim;
                let mut a1 = vec![0.0f64; h];
                let mut m1 = vec![0.0f64; h];
                for k in 0..h {
                    let row = k * d;
                    let mut acc = f64::from(self.params.b1[k]);
                    for j in 0..d {
                        acc += f64::from(self.params.w1[row + j]) * f64::from(z[j]);
                    }
                    a1[k] = acc;
                    let (act, _) = silu_and_deriv(acc);
                    m1[k] = act;
                }
                let mut u = vec![0.0f64; d];
                for i in 0..d {
                    let row = i * h;
                    let mut acc = f64::from(self.params.b2[i]);
                    for k in 0..h {
                        acc += f64::from(self.params.w2[row + k]) * m1[k];
                    }
                    u[i] = acc;
                }
                (u, a1, m1)
            }
        };

        // LayerNorm over pre_ln
        let d_f64 = usize_to_f64(d);
        let mean: f64 = pre_ln.iter().sum::<f64>() / d_f64;
        let var: f64 = pre_ln
            .iter()
            .map(|&v| {
                let diff = v - mean;
                diff * diff
            })
            .sum::<f64>()
            / d_f64;
        let inv_std = 1.0 / (var + LAYER_NORM_EPS).sqrt();

        let mut ln_normed = vec![0.0f64; d];
        let mut pred = vec![0.0f64; d];
        for i in 0..d {
            let u_hat = (pre_ln[i] - mean) * inv_std;
            ln_normed[i] = u_hat;
            let ln_out =
                f64::from(self.params.ln_gamma[i]) * u_hat + f64::from(self.params.ln_beta[i]);
            pred[i] = f64::from(z[i]) + ln_out;
        }

        Ok((pred, pre_ln, ln_normed, inv_std, mlp_pre_act, mlp_act))
    }

    /// Strictly causal read-only prediction `f_theta(z)` (zero mutation).
    pub fn predict(&self, z: &[f32]) -> Result<Vec<f32>, LatentStateError> {
        let (pred, ..) = self.forward_cache(z)?;
        Ok(pred.into_iter().map(f64_to_f32).collect())
    }

    /// Observe `(z, target)` by computing the causal prediction, MSE, and scalar surprise
    /// without mutating fast weights.
    pub fn observe(
        &self,
        z: &[f32],
        target: &[f32],
    ) -> Result<FastWeightObservation, LatentStateError> {
        let d = self.config.dim;
        if target.len() != d {
            return Err(LatentStateError::DimensionMismatch {
                field: "target",
                expected: d,
                actual: target.len(),
            });
        }
        validate_finite(target, "target")?;

        let (pred_f64, ..) = self.forward_cache(z)?;
        let mse_f64: f64 = pred_f64
            .iter()
            .zip(target.iter())
            .map(|(&p, &t)| {
                let diff = p - f64::from(t);
                diff * diff
            })
            .sum::<f64>()
            / usize_to_f64(d);
        let surprise_f64 = mse_f64.sqrt();

        Ok(FastWeightObservation {
            prediction: pred_f64.into_iter().map(f64_to_f32).collect(),
            mse: f64_to_f32(mse_f64),
            surprise: f64_to_f32(surprise_f64),
        })
    }

    /// Smooth causal surprise gate in `[0, 1]` modulating fast-weight update step size.
    pub fn surprise_gate(&self, surprise: f32) -> f32 {
        if !surprise.is_finite() {
            return 0.0;
        }
        let beta = f64::from(self.config.surprise_gate_beta);
        if beta == 0.0 {
            return 1.0;
        }
        let thresh = f64::from(self.config.surprise_threshold);
        f64_to_f32(sigmoid_f64(beta * (f64::from(surprise) - thresh)))
    }

    /// Execute one strictly causal test-time step:
    /// `predict -> observe -> surprise_gate -> analytical backward gradient update`.
    ///
    /// Loss minimized per step is `L = 0.5 * mean((f_theta(z) - target)^2)`, using exact
    /// reverse-mode gradients through the residual connection, LayerNorm, and linear/2-layer
    /// SiLU MLP accumulated in `f64`.
    pub fn update(
        &mut self,
        z: &[f32],
        target: &[f32],
    ) -> Result<FastWeightUpdateReport, LatentStateError> {
        let d = self.config.dim;
        if target.len() != d {
            return Err(LatentStateError::DimensionMismatch {
                field: "target",
                expected: d,
                actual: target.len(),
            });
        }
        validate_finite(target, "target")?;

        // 1. Causal predict (strictly using current weights before seeing target)
        let (pred_f64, _pre_ln, ln_normed, inv_std, mlp_pre_act, mlp_act) =
            self.forward_cache(z)?;

        // 2. Observe error & surprise
        let d_f64 = usize_to_f64(d);
        let mut g_out = vec![0.0f64; d];
        let mut sq_err_sum = 0.0f64;
        for i in 0..d {
            let diff = pred_f64[i] - f64::from(target[i]);
            sq_err_sum += diff * diff;
            g_out[i] = diff / d_f64;
        }
        let mse_f64 = sq_err_sum / d_f64;
        let surprise_f64 = mse_f64.sqrt();
        let surprise_f32 = f64_to_f32(surprise_f64);

        // 3. Surprise gate -> effective learning rate
        let gate_f32 = self.surprise_gate(surprise_f32);
        let eff_lr = f64::from(self.config.base_lr) * f64::from(gate_f32);

        // 4. Exact analytical backward through residual + LayerNorm
        let mut g_ln_gamma = vec![0.0f64; d];
        let mut g_ln_beta = vec![0.0f64; d];
        let mut g_uhat = vec![0.0f64; d];
        let mut c1 = 0.0f64;
        let mut c2 = 0.0f64;
        for i in 0..d {
            g_ln_gamma[i] = g_out[i] * ln_normed[i];
            g_ln_beta[i] = g_out[i];
            let guh = g_out[i] * f64::from(self.params.ln_gamma[i]);
            g_uhat[i] = guh;
            c1 += guh;
            c2 += guh * ln_normed[i];
        }
        c1 /= d_f64;
        c2 /= d_f64;

        let mut g_u = vec![0.0f64; d];
        for i in 0..d {
            g_u[i] = inv_std * (g_uhat[i] - c1 - ln_normed[i] * c2);
        }

        // 5. Exact analytical backward through inner TTTLinear / TTTMLP
        let (g_w1, g_b1, g_w2, g_b2) = match self.config.kind {
            FastWeightKind::TTTLinear => {
                let mut gw1 = vec![0.0f64; d * d];
                let gb1 = g_u.clone();
                for i in 0..d {
                    let row = i * d;
                    let gui = g_u[i];
                    for j in 0..d {
                        gw1[row + j] = gui * f64::from(z[j]);
                    }
                }
                (gw1, gb1, Vec::new(), Vec::new())
            }
            FastWeightKind::TTTMLP => {
                let h = self.config.hidden_dim;
                let mut gw2 = vec![0.0f64; d * h];
                let gb2 = g_u.clone();
                let mut g_m1 = vec![0.0f64; h];
                for i in 0..d {
                    let row = i * h;
                    let gui = g_u[i];
                    for k in 0..h {
                        gw2[row + k] = gui * mlp_act[k];
                        g_m1[k] += f64::from(self.params.w2[row + k]) * gui;
                    }
                }
                let mut gw1 = vec![0.0f64; h * d];
                let mut gb1 = vec![0.0f64; h];
                for k in 0..h {
                    let (_, d_silu) = silu_and_deriv(mlp_pre_act[k]);
                    let ga1 = g_m1[k] * d_silu;
                    gb1[k] = ga1;
                    let row = k * d;
                    for j in 0..d {
                        gw1[row + j] = ga1 * f64::from(z[j]);
                    }
                }
                (gw1, gb1, gw2, gb2)
            }
        };

        // 6. Global L2 gradient norm & clipping
        let grad_sq: f64 = g_w1
            .iter()
            .chain(g_b1.iter())
            .chain(g_w2.iter())
            .chain(g_b2.iter())
            .chain(g_ln_gamma.iter())
            .chain(g_ln_beta.iter())
            .map(|&g| g * g)
            .sum();
        let grad_norm = grad_sq.sqrt();
        let clip = f64::from(self.config.grad_clip_norm);
        let grad_scale = if clip > 0.0 && grad_norm > clip {
            clip / grad_norm
        } else {
            1.0
        };

        // 7. Apply CoW gradient step to fast weights only (foundation weights untouched)
        if eff_lr > 0.0 && grad_norm.is_finite() {
            let wd = f64::from(self.config.weight_decay);
            let max_norm = f64::from(self.config.max_weight_norm);

            {
                let w1 = Arc::make_mut(&mut self.params.w1);
                for (w, &g) in w1.iter_mut().zip(g_w1.iter()) {
                    let wf = f64::from(*w);
                    *w = f64_to_f32(wf - eff_lr * (g * grad_scale + wd * wf));
                }
                clamp_tensor_norm(w1, max_norm);
            }
            {
                let b1 = Arc::make_mut(&mut self.params.b1);
                for (b, &g) in b1.iter_mut().zip(g_b1.iter()) {
                    *b = f64_to_f32(f64::from(*b) - eff_lr * g * grad_scale);
                }
                clamp_tensor_norm(b1, max_norm);
            }
            if self.config.kind == FastWeightKind::TTTMLP {
                {
                    let w2 = Arc::make_mut(&mut self.params.w2);
                    for (w, &g) in w2.iter_mut().zip(g_w2.iter()) {
                        let wf = f64::from(*w);
                        *w = f64_to_f32(wf - eff_lr * (g * grad_scale + wd * wf));
                    }
                    clamp_tensor_norm(w2, max_norm);
                }
                {
                    let b2 = Arc::make_mut(&mut self.params.b2);
                    for (b, &g) in b2.iter_mut().zip(g_b2.iter()) {
                        *b = f64_to_f32(f64::from(*b) - eff_lr * g * grad_scale);
                    }
                    clamp_tensor_norm(b2, max_norm);
                }
            }
            {
                let ln_g = Arc::make_mut(&mut self.params.ln_gamma);
                for (g_param, &g) in ln_g.iter_mut().zip(g_ln_gamma.iter()) {
                    *g_param = f64_to_f32(f64::from(*g_param) - eff_lr * g * grad_scale);
                }
                clamp_tensor_norm(ln_g, max_norm);
            }
            {
                let ln_b = Arc::make_mut(&mut self.params.ln_beta);
                for (b_param, &g) in ln_b.iter_mut().zip(g_ln_beta.iter()) {
                    *b_param = f64_to_f32(f64::from(*b_param) - eff_lr * g * grad_scale);
                }
                clamp_tensor_norm(ln_b, max_norm);
            }
        }

        // 8. Update counters and surprise EMA
        let decay = f64::from(self.config.surprise_ema_decay);
        self.surprise_ema = if self.step == 0 {
            surprise_f64
        } else {
            decay * self.surprise_ema + (1.0 - decay) * surprise_f64
        };
        self.step = self.step.saturating_add(1);
        self.version = self.version.saturating_add(1);

        Ok(FastWeightUpdateReport {
            step: self.step,
            version: self.version,
            prediction: pred_f64.into_iter().map(f64_to_f32).collect(),
            mse: f64_to_f32(mse_f64),
            surprise: surprise_f32,
            gate: gate_f32,
            effective_lr: f64_to_f32(eff_lr),
            grad_norm: f64_to_f32(grad_norm),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_foundation_digest(tag: u8) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(b"foundation-weights-");
        h.update([tag]);
        h.finalize().into()
    }

    fn det_vec(len: usize, seed: u64, scale: f64) -> Vec<f32> {
        let mut rng = seed;
        (0..len)
            .map(|_| f64_to_f32(splitmix64_next(&mut rng) * scale))
            .collect()
    }

    #[test]
    fn mvcc_latent_state_cow_branching_and_immutability() {
        let root = LatentState::new(
            vec![1.0, 2.0, 3.0],
            vec![0.5, -0.5],
            vec![0.1, 0.2, 0.3, 0.4],
            vec![0.05, 0.05],
        )
        .expect("valid root state");
        assert_eq!(root.version(), 0);
        assert_eq!(root.parent_version(), None);
        assert_eq!(root.step(), 0);
        let root_digest = root.digest();

        // O(1) branch shares every single underlying Arc<[f32]> buffer.
        let branch_a = root.branch();
        let branch_b = root.branch();
        assert_eq!(root.shared_buffers(&branch_a), (true, true, true, true));
        assert_eq!(root.shared_buffers(&branch_b), (true, true, true, true));

        // Advancing branch A with only `state` replaced shares obs, goal, uncertainty.
        let a1 = branch_a
            .advance(None, None, Some(vec![1.1, 1.2, 1.3, 1.4]), None)
            .expect("advance a1");
        assert_eq!(a1.version(), 1);
        assert_eq!(a1.parent_version(), Some(0));
        assert_eq!(a1.step(), 1);
        assert_eq!(root.shared_buffers(&a1), (true, true, false, true));

        // Advancing branch B with only `obs` and `uncertainty` leaves root & a1 untouched.
        let b1 = branch_b
            .advance(Some(vec![9.0, 8.0, 7.0]), None, None, Some(vec![0.9, 0.8]))
            .expect("advance b1");
        assert_eq!(root.shared_buffers(&b1), (false, true, true, false));
        assert_eq!(root.digest(), root_digest);
        assert_eq!(a1.obs(), &[1.0, 2.0, 3.0]);
        assert_eq!(b1.state(), &[0.1, 0.2, 0.3, 0.4]);
        assert_ne!(a1.digest(), b1.digest());

        // History index retains versions cleanly.
        let mut hist = LatentStateHistory::new(root.clone());
        hist.record(a1.clone());
        assert_eq!(hist.len(), 2);
        assert_eq!(hist.head().version(), 1);
        assert_eq!(hist.get(0).expect("v0").digest(), root_digest);
    }

    #[test]
    fn fast_weight_causal_non_leakage_both_architectures() {
        let fd = sample_foundation_digest(1);
        for cfg in [FastWeightConfig::linear(8), FastWeightConfig::mlp(8, 16)] {
            let mut fw_a = FastWeightState::new(fd, cfg.clone()).unwrap();
            let mut fw_b = FastWeightState::new(fd, cfg).unwrap();

            let z_seq: Vec<Vec<f32>> = (0..12)
                .map(|t| det_vec(8, 100 + u64::try_from(t).unwrap(), 1.0))
                .collect();
            let y_seq_a: Vec<Vec<f32>> = (0..12)
                .map(|t| det_vec(8, 200 + u64::try_from(t).unwrap(), 1.0))
                .collect();
            let mut y_seq_b = y_seq_a.clone();
            // Perturb future steps t >= 6 dramatically in stream B.
            for t in 6..12 {
                for v in &mut y_seq_b[t] {
                    *v += 50.0;
                }
            }
            let mut z_seq_b = z_seq.clone();
            for t in 6..12 {
                for v in &mut z_seq_b[t] {
                    *v -= 25.0;
                }
            }

            // Up to and including prediction at step t=5, stream B must be bit-identical to A.
            for t in 0..6 {
                let pred_a = fw_a.predict(&z_seq[t]).unwrap();
                let pred_b = fw_b.predict(&z_seq_b[t]).unwrap();
                assert_eq!(
                    pred_a, pred_b,
                    "causal leakage detected at step {t}: future perturbation affected predict(z_t)"
                );
                let rep_a = fw_a.update(&z_seq[t], &y_seq_a[t]).unwrap();
                let rep_b = fw_b.update(&z_seq_b[t], &y_seq_b[t]).unwrap();
                assert_eq!(rep_a.prediction, pred_a);
                assert_eq!(rep_b.prediction, pred_b);
            }

            // At step t=6, predict(z_6) uses ONLY updates 0..6 (still identical before update 6!).
            let pred_a_6 = fw_a.predict(&z_seq[6]).unwrap();
            let pred_b_6 = fw_b.predict(&z_seq[6]).unwrap();
            assert_eq!(pred_a_6, pred_b_6);

            // Perturbing z_{t+1} (z_7) never affects predict(z_6) or update(z_6, y_6).
            fw_a.update(&z_seq[6], &y_seq_a[6]).unwrap();
            fw_b.update(&z_seq_b[6], &y_seq_b[6]).unwrap();
            assert_ne!(fw_a.weights_digest(), fw_b.weights_digest());
        }
    }

    #[test]
    fn fast_weight_transactional_snapshot_update_rollback_bit_identical() {
        let fd = sample_foundation_digest(2);
        for cfg in [FastWeightConfig::linear(12), FastWeightConfig::mlp(12, 24)] {
            let mut fw = FastWeightState::new(fd, cfg).unwrap();

            // Warm up 5 committed steps.
            for t in 0..5u64 {
                let z = det_vec(12, 10 + t, 0.8);
                let y = det_vec(12, 50 + t, 0.8);
                fw.update(&z, &y).unwrap();
            }

            // Capture explicit snapshot and begin transaction.
            let snap_before = fw.snapshot();
            let digest_before = fw.weights_digest();
            let version_before = fw.version();
            let step_before = fw.step();
            let ema_before = fw.surprise_ema().to_bits();
            let probe_z = det_vec(12, 999, 1.0);
            let pred_before = fw.predict(&probe_z).unwrap();

            let tx_v = fw.begin_tx().unwrap();
            assert_eq!(tx_v, version_before);
            assert!(fw.in_transaction());

            // Apply N=25 speculative updates inside the transaction.
            for t in 0..25u64 {
                let z = det_vec(12, 500 + t, 1.2);
                let y = det_vec(12, 900 + t, 1.2);
                fw.update(&z, &y).unwrap();
            }
            assert_eq!(fw.version(), version_before + 25);
            assert_ne!(fw.weights_digest(), digest_before);
            assert_eq!(fw.foundation_digest(), fd);

            // Rollback must restore bit-identical weights, version, step, EMA, and prediction.
            let rolled_v = fw.rollback().unwrap();
            assert_eq!(rolled_v, version_before);
            assert!(!fw.in_transaction());
            assert_eq!(fw.version(), version_before);
            assert_eq!(fw.step(), step_before);
            assert_eq!(fw.surprise_ema().to_bits(), ema_before);
            assert_eq!(fw.weights_digest(), digest_before);
            assert_eq!(fw.weights_digest(), snap_before.digest());
            assert_eq!(fw.predict(&probe_z).unwrap(), pred_before);

            // Also verify commit path + explicit snapshot restore + foundation digest isolation.
            fw.begin_tx().unwrap();
            fw.update(&det_vec(12, 1234, 1.0), &det_vec(12, 5678, 1.0))
                .unwrap();
            let committed_v = fw.commit().unwrap();
            assert_eq!(committed_v, version_before + 1);
            assert!(!fw.in_transaction());
            assert_ne!(fw.weights_digest(), digest_before);

            // Explicit restore from earlier snapshot returns bit-identical state.
            fw.restore(&snap_before).unwrap();
            assert_eq!(fw.weights_digest(), digest_before);

            // Snapshot from a different foundation model fails closed.
            let other_fw = FastWeightState::new(
                sample_foundation_digest(99),
                FastWeightConfig::linear(12),
            )
            .unwrap();
            let other_snap = other_fw.snapshot();
            assert_eq!(
                fw.restore(&other_snap),
                Err(LatentStateError::FoundationDigestMismatch)
            );
        }
    }

    #[test]
    fn fast_weight_constant_o1_state_bytes_across_horizon() {
        let fd = sample_foundation_digest(3);
        for cfg in [FastWeightConfig::linear(16), FastWeightConfig::mlp(16, 32)] {
            let mut fw = FastWeightState::new(fd, cfg).unwrap();
            let baseline_bytes = fw.state_bytes();
            assert!(baseline_bytes > 0);

            for t in 1..=200u64 {
                let z = det_vec(16, 1000 + t, 1.0);
                let y = det_vec(16, 2000 + t, 1.0);
                fw.update(&z, &y).unwrap();
                if matches!(t, 10 | 25 | 50 | 100 | 150 | 200) {
                    assert_eq!(
                        fw.state_bytes(),
                        baseline_bytes,
                        "state_bytes grew at T={t}: expected O(1) {baseline_bytes}, got {}",
                        fw.state_bytes()
                    );
                }
            }
        }
    }

    #[test]
    fn fast_weight_analytical_gradient_matches_finite_difference() {
        // Verify exact reverse-mode gradients for both TTTLinear and TTTMLP by comparing
        // a single tiny gradient step's directional loss reduction against finite differences.
        let fd = sample_foundation_digest(4);
        for (mut cfg, lr) in [
            (FastWeightConfig::linear(6), 1e-6_f32),
            (FastWeightConfig::mlp(6, 10), 1e-7_f32),
        ] {
            cfg.base_lr = lr;
            cfg.weight_decay = 0.0;
            cfg.surprise_gate_beta = 0.0; // gate = 1.0
            cfg.grad_clip_norm = 0.0;
            cfg.max_weight_norm = 0.0;

            let mut fw = FastWeightState::new(fd, cfg).unwrap();
            let z = det_vec(6, 42, 0.9);
            let target = det_vec(6, 84, 0.9);

            let obs_before = fw.observe(&z, &target).unwrap();
            let loss_before = 0.5 * f64::from(obs_before.mse);
            let rep = fw.update(&z, &target).unwrap();
            let obs_after = fw.observe(&z, &target).unwrap();
            let loss_after = 0.5 * f64::from(obs_after.mse);

            // First-order Taylor identity:
            // L(theta - lr * g) - L(theta) = -lr * ||g||^2 + O(lr^2).
            let expected_delta =
                -f64::from(rep.effective_lr) * f64::from(rep.grad_norm) * f64::from(rep.grad_norm);
            let actual_delta = loss_after - loss_before;
            let rel_err = ((actual_delta - expected_delta) / expected_delta.abs().max(1e-12)).abs();
            eprintln!(
                "[{:?}] Taylor grad check: actual={actual_delta:.6e}, expected={expected_delta:.6e}, rel_err={rel_err:.3e}",
                fw.config().kind
            );
            assert!(
                actual_delta < 0.0 && rel_err < 5e-3,
                "Taylor gradient descent identity failed for {:?}: actual={actual_delta:.6e}, expected={expected_delta:.6e}, rel_err={rel_err:.3e}",
                fw.config().kind
            );
        }
    }

    #[test]
    fn fast_weight_held_out_shifted_dynamics_mse_reduction_over_frozen_baseline() {
        // Construct a shifted latent dynamics regime:
        // y_t = z_t + shifted_delta(z_t) where shifted_delta is a smooth nonlinear/affine
        // shift unknown to the frozen baseline (which has zero adaptation).
        let dim = 8usize;
        let fd = sample_foundation_digest(5);

        // Fixed target dynamics operator (unknown to frozen baseline).
        let a_mat = det_vec(dim * dim, 7001, 0.45);
        let bias = det_vec(dim, 7002, 0.35);
        let shifted_target = |z: &[f32]| -> Vec<f32> {
            (0..dim)
                .map(|i| {
                    let mut lin = f64::from(bias[i]);
                    for j in 0..dim {
                        lin += f64::from(a_mat[i * dim + j]) * f64::from(z[j]);
                    }
                    // Smooth nonlinear residual on top of identity carry.
                    f64_to_f32(f64::from(z[i]) + lin.tanh() * 0.8 + 0.15 * lin)
                })
                .collect()
        };

        // Online adaptation stream (120 steps) and disjoint held-out test set (40 samples).
        let adapt_zs: Vec<Vec<f32>> = (0..120u64).map(|t| det_vec(dim, 8000 + t, 1.0)).collect();
        let heldout_zs: Vec<Vec<f32>> = (0..40u64).map(|t| det_vec(dim, 9500 + t, 1.0)).collect();
        let heldout_ys: Vec<Vec<f32>> = heldout_zs.iter().map(|z| shifted_target(z)).collect();

        for mut cfg in [FastWeightConfig::linear(dim), FastWeightConfig::mlp(dim, 24)] {
            cfg.base_lr = 0.25;
            cfg.weight_decay = 1e-4;
            cfg.surprise_gate_beta = 3.0;
            cfg.surprise_threshold = 0.02;

            let frozen = FastWeightState::new(fd, cfg.clone()).unwrap();
            let mut adapted = FastWeightState::new(fd, cfg).unwrap();

            // Frozen baseline held-out MSE
            let frozen_mse: f64 = heldout_zs
                .iter()
                .zip(heldout_ys.iter())
                .map(|(z, y)| f64::from(frozen.observe(z, y).unwrap().mse))
                .sum::<f64>()
                / usize_to_f64(heldout_zs.len());

            // Causal online adaptation (strictly on adapt_zs, never touching heldout_zs)
            for z in &adapt_zs {
                let y = shifted_target(z);
                adapted.update(z, &y).unwrap();
            }

            // Adapted held-out MSE (strictly read-only evaluation on unseen heldout_zs)
            let adapted_mse: f64 = heldout_zs
                .iter()
                .zip(heldout_ys.iter())
                .map(|(z, y)| f64::from(adapted.observe(z, y).unwrap().mse))
                .sum::<f64>()
                / usize_to_f64(heldout_zs.len());

            eprintln!(
                "[{:?}] held-out shifted-dynamics MSE: frozen={frozen_mse:.4}, adapted={adapted_mse:.4} ({:.1}% reduction)",
                adapted.config().kind,
                (1.0 - adapted_mse / frozen_mse) * 100.0
            );
            assert!(
                adapted_mse < frozen_mse * 0.5,
                "{:?} failed to reduce held-out shifted-dynamics MSE by >=50%: frozen={frozen_mse:.4}, adapted={adapted_mse:.4}",
                adapted.config().kind
            );
        }
    }
}
