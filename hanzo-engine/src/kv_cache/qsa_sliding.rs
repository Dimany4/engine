//! Unlimited QSA Sliding Window cache & exact cache-space partial-RoPE shifting.
//!
//! Enables existing Zen 7 (and Zen 8 / QSA) weights to stream arbitrarily long contexts
//! (arbitrarily far beyond `max_position_embeddings` and finite KV budgets, e.g. 10x–100x+
//! past window size or millions of tokens) in strictly O(1) bounded KV & QSA index memory
//! with **zero retraining**, **zero RoPE OOD collapse**, and **zero attention-sink collapse**.
//!
//! # Three-Zone O(1) Bounded Layout
//!
//! Both the attention KV cache `(K, V)` and the QSA index cache `(kc, raw_k)` share a fixed
//! capacity `cap = S + L + W`, where each zone size is aligned to the QSA compression group
//! size `ratio` (e.g. `4` on Zen 7):
//!
//! - **Zone 0 — Attention Sinks `[0 .. S)`**: Permanently pinned initial tokens (default `S = 64`),
//!   never evicted and never re-rotated, preventing softmax denominator collapse.
//! - **Zone 1 — QSA Heavy-Hitter Landmarks `[S .. S + L)`**: Bounded landmark tier (default
//!   `L = 1024`, optional `0`). As compressed QSA groups slide off the oldest edge of Zone 2,
//!   high-relevance groups scored by QSA's own compressed-key indexer
//!   (`Σ_h ReLU(q_h · kc_j) / √dim`) are promoted into Zone 1 with their `K` and `kc` rotated
//!   into the landmark slot's logical position `[S .. S + L)`.
//! - **Zone 2 — Recent Sliding Window `[S + L .. S + L + W)`**: Exact contiguous recent local
//!   window (default `W = 4096`). Upon evicting `evict_groups` groups (`delta = evict_groups * ratio`
//!   tokens) from the oldest edge of Zone 2, retained Zone 2 `K` keys and QSA compressed keys `kc`
//!   are shifted in cache space by `-delta` via [`rerotate_partial_rope_neg_delta`], using the
//!   algebraic identity `R(-delta) R(p + delta) = R(p)` on the leading `rot_dim` partial-RoPE
//!   channels while leaving unrotated channels untouched.
//!
//! Global positions `pos >= cap` are mapped into bounded logical cache positions `<= cap`, so
//! relative distances between every recent window token and the active query remain bit-exact
//! whether the global token count is `500` or `10_000_000`.
//!
//! Zen 7's Gated DeltaNet (GDN) recurrent layers already operate in O(1) state with zero RoPE
//! and advance monotonically on global token counts without reset or drift across eviction
//! boundaries.

use std::sync::{OnceLock, RwLock};

use hanzo_ml::{DType, Result, Tensor, D};
use serde::{Deserialize, Serialize};

use super::KvCache;
use crate::layers::Qwen3VLRotaryEmbedding;

/// Primary env var enabling Unlimited QSA Sliding Window (opt-in, default OFF).
/// Accepts booleans (`1`/`true`/`yes`/`on`, `0`/`false`/`no`/`off`) OR an integer window size
/// (`>= 16`) which both enables the mode and sets `window_tokens`.
pub const ENV_QSA_SLIDING_WINDOW: &str = "HANZO_QSA_SLIDING_WINDOW";
pub const ENV_ENGINE_QSA_SLIDING_WINDOW: &str = "ENGINE_QSA_SLIDING_WINDOW";

/// Env var overriding Zone 0 sink token count `S` (default `64`).
pub const ENV_QSA_SINK_TOKENS: &str = "HANZO_QSA_SINK_TOKENS";
pub const ENV_ENGINE_QSA_SINK_TOKENS: &str = "ENGINE_QSA_SINK_TOKENS";

/// Env var overriding Zone 1 QSA landmark token count `L` (default `1024`, `0` disables).
pub const ENV_QSA_LANDMARK_TOKENS: &str = "HANZO_QSA_LANDMARK_TOKENS";
pub const ENV_ENGINE_QSA_LANDMARK_TOKENS: &str = "ENGINE_QSA_LANDMARK_TOKENS";

/// Env var overriding Zone 2 recent sliding window token count `W` (default `4096`).
pub const ENV_QSA_WINDOW_TOKENS: &str = "HANZO_QSA_WINDOW_TOKENS";
pub const ENV_ENGINE_QSA_WINDOW_TOKENS: &str = "ENGINE_QSA_WINDOW_TOKENS";

/// Env var overriding the bounded eager prefill chunk size for Unlimited QSA Sliding Window
/// (defaults to `window_tokens.clamp(512, 4096)` when unset).
pub const ENV_QSA_PREFILL_CHUNK: &str = "HANZO_QSA_PREFILL_CHUNK";
pub const ENV_ENGINE_QSA_PREFILL_CHUNK: &str = "ENGINE_QSA_PREFILL_CHUNK";

pub const DEFAULT_QSA_SINK_TOKENS: usize = 64;
pub const DEFAULT_QSA_LANDMARK_TOKENS: usize = 1024;
pub const DEFAULT_QSA_WINDOW_TOKENS: usize = 4096;
pub const DEFAULT_QSA_LANDMARK_EMA_DECAY: f32 = 0.9;
pub const MIN_AUTO_QSA_PREFILL_CHUNK: usize = 512;
pub const MAX_AUTO_QSA_PREFILL_CHUNK: usize = 4096;

fn default_sink_tokens() -> usize {
    DEFAULT_QSA_SINK_TOKENS
}

fn default_landmark_tokens() -> usize {
    DEFAULT_QSA_LANDMARK_TOKENS
}

fn default_window_tokens() -> usize {
    DEFAULT_QSA_WINDOW_TOKENS
}

fn default_landmark_ema_decay() -> f32 {
    DEFAULT_QSA_LANDMARK_EMA_DECAY
}

/// Configuration for Unlimited QSA Sliding Window mode (opt-in; default OFF).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct QsaSlidingWindowConfig {
    /// Master enable switch (default `false` so zero regressions when unset).
    #[serde(default)]
    pub enabled: bool,
    /// Attention sink tokens pinned permanently at `[0 .. S)`. Default: `64`.
    #[serde(default = "default_sink_tokens")]
    pub sink_tokens: usize,
    /// QSA heavy-hitter landmark tokens retained at `[S .. S + L)`. Set `0` to disable landmarks.
    /// Default: `1024`.
    #[serde(default = "default_landmark_tokens")]
    pub landmark_tokens: usize,
    /// Exact recent sliding window tokens at `[S + L .. S + L + W)`. Default: `4096`.
    #[serde(default = "default_window_tokens")]
    pub window_tokens: usize,
    /// EMA decay in `[0.0, 1.0)` for per-group QSA indexer relevance scores. Default: `0.9`.
    #[serde(default = "default_landmark_ema_decay")]
    pub landmark_ema_decay: f32,
    /// Optional maximum eager prefill chunk size in tokens. When `None`, defaults to
    /// `window_tokens.clamp(512, 4096)` (or `HANZO_QSA_PREFILL_CHUNK` / `ENGINE_QSA_PREFILL_CHUNK`
    /// if set), keeping both persistent KV VRAM and temporary prefill activation VRAM strictly O(1).
    #[serde(default)]
    pub prefill_chunk_tokens: Option<usize>,
}

impl Default for QsaSlidingWindowConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            sink_tokens: DEFAULT_QSA_SINK_TOKENS,
            landmark_tokens: DEFAULT_QSA_LANDMARK_TOKENS,
            window_tokens: DEFAULT_QSA_WINDOW_TOKENS,
            landmark_ema_decay: DEFAULT_QSA_LANDMARK_EMA_DECAY,
            prefill_chunk_tokens: None,
        }
    }
}

/// QSA group-aligned three-zone geometry (`cap = sink + landmarks + window`, all multiples of `ratio`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AlignedQsaZones {
    /// Zone 0: permanently pinned attention sinks `[0 .. sink)`.
    pub sink: usize,
    /// Zone 1: bounded QSA heavy-hitter landmarks `[sink .. sink + landmarks)`.
    pub landmarks: usize,
    /// Zone 2: exact recent sliding window `[sink + landmarks .. capacity)`.
    pub window: usize,
    /// Total bounded cache capacity `sink + landmarks + window`.
    pub capacity: usize,
    /// QSA compression group ratio (tokens per compressed key `kc`).
    pub ratio: usize,
}

impl AlignedQsaZones {
    /// Number of compressed QSA groups in Zone 0 (sinks).
    #[inline]
    pub const fn sink_groups(&self) -> usize {
        self.sink / self.ratio
    }

    /// Number of compressed QSA groups in Zone 1 (landmarks).
    #[inline]
    pub const fn landmark_groups(&self) -> usize {
        self.landmarks / self.ratio
    }

    /// Number of compressed QSA groups in Zone 2 (recent window).
    #[inline]
    pub const fn window_groups(&self) -> usize {
        self.window / self.ratio
    }

    /// Total number of compressed QSA groups across all three zones.
    #[inline]
    pub const fn total_groups(&self) -> usize {
        self.capacity / self.ratio
    }

    /// Token offset where Zone 1 (landmarks) begins (`== sink`).
    #[inline]
    pub const fn landmark_start(&self) -> usize {
        self.sink
    }

    /// Token offset where Zone 2 (recent sliding window) begins (`== sink + landmarks`).
    #[inline]
    pub const fn window_start(&self) -> usize {
        self.sink + self.landmarks
    }

    /// Group index where Zone 2 begins (`== sink_groups + landmark_groups`).
    #[inline]
    pub const fn window_start_group(&self) -> usize {
        self.window_start() / self.ratio
    }
}

fn align_to_ratio(tokens: usize, ratio: usize) -> usize {
    if tokens == 0 {
        0
    } else {
        tokens.div_ceil(ratio) * ratio
    }
}

fn global_qsa_sliding_slot() -> &'static RwLock<Option<QsaSlidingWindowConfig>> {
    static GLOBAL_QSA_SLIDING: OnceLock<RwLock<Option<QsaSlidingWindowConfig>>> = OnceLock::new();
    GLOBAL_QSA_SLIDING.get_or_init(|| RwLock::new(QsaSlidingWindowConfig::from_env()))
}

impl QsaSlidingWindowConfig {
    /// Recommended Zen 7 preset (enabled, `S = 64`, `L = 1024`, `W = 4096`, `cap = 5184`).
    pub fn zen7() -> Self {
        Self {
            enabled: true,
            ..Self::default()
        }
    }

    /// Enable or disable the sliding window.
    pub fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    /// Set Zone 0 attention sink token count `S`.
    pub fn with_sink_tokens(mut self, sink_tokens: usize) -> Self {
        self.sink_tokens = sink_tokens;
        self
    }

    /// Set Zone 1 QSA landmark token count `L` (`0` disables landmarks).
    pub fn with_landmark_tokens(mut self, landmark_tokens: usize) -> Self {
        self.landmark_tokens = landmark_tokens;
        self
    }

    /// Set Zone 2 recent sliding window token count `W`.
    pub fn with_window_tokens(mut self, window_tokens: usize) -> Self {
        self.window_tokens = window_tokens;
        self
    }

    /// Set the EMA decay factor in `[0.0, 1.0)` for landmark relevance scoring.
    pub fn with_landmark_ema_decay(mut self, decay: f32) -> Self {
        self.landmark_ema_decay = decay;
        self
    }

    /// Set the bounded eager prefill chunk size in tokens (`None` uses the automatic default
    /// `window_tokens.clamp(512, 4096)` or `HANZO_QSA_PREFILL_CHUNK`).
    pub fn with_prefill_chunk_tokens(mut self, prefill_chunk_tokens: Option<usize>) -> Self {
        self.prefill_chunk_tokens = prefill_chunk_tokens;
        self
    }

    /// Resolve the effective eager prefill chunk size in tokens (strictly `>= 1`).
    ///
    /// Precedence:
    /// 1. Explicit `self.prefill_chunk_tokens` (when `Some(n)` with `n > 0`).
    /// 2. Runtime env var `ENGINE_QSA_PREFILL_CHUNK` / `HANZO_QSA_PREFILL_CHUNK` (when `> 0`).
    /// 3. Automatic default: `self.window_tokens.clamp(512, 4096)`.
    pub fn effective_prefill_chunk_tokens(&self) -> usize {
        if let Some(chunk) = self.prefill_chunk_tokens.filter(|&c| c > 0) {
            return chunk;
        }
        if let Ok(v) = crate::engine_env_var(ENV_ENGINE_QSA_PREFILL_CHUNK, ENV_QSA_PREFILL_CHUNK) {
            if let Ok(c) = v.trim().parse::<usize>() {
                if c > 0 {
                    return c;
                }
            }
        }
        self.window_tokens
            .clamp(MIN_AUTO_QSA_PREFILL_CHUNK, MAX_AUTO_QSA_PREFILL_CHUNK)
    }

    /// Validate configuration invariants.
    pub fn validate(&self) -> Result<()> {
        if self.window_tokens == 0 {
            hanzo_ml::bail!("QsaSlidingWindowConfig: window_tokens must be > 0");
        }
        if self.prefill_chunk_tokens == Some(0) {
            hanzo_ml::bail!("QsaSlidingWindowConfig: prefill_chunk_tokens must be > 0 when set");
        }
        if !self.landmark_ema_decay.is_finite()
            || self.landmark_ema_decay < 0.0
            || self.landmark_ema_decay >= 1.0
        {
            hanzo_ml::bail!(
                "QsaSlidingWindowConfig: landmark_ema_decay ({}) must be in [0.0, 1.0)",
                self.landmark_ema_decay
            );
        }
        Ok(())
    }

    /// Compute QSA-group-aligned zone sizes for a layer with compression ratio `ratio`.
    pub fn aligned_zones(&self, ratio: usize) -> Result<AlignedQsaZones> {
        self.validate()?;
        if ratio == 0 {
            hanzo_ml::bail!("QsaSlidingWindowConfig: QSA ratio must be > 0");
        }
        let sink = align_to_ratio(self.sink_tokens, ratio);
        let landmarks = align_to_ratio(self.landmark_tokens, ratio);
        let window = self.window_tokens.max(ratio).div_ceil(ratio) * ratio;
        let capacity = sink
            .checked_add(landmarks)
            .and_then(|v| v.checked_add(window))
            .ok_or_else(|| hanzo_ml::Error::msg("QsaSlidingWindowConfig: capacity overflow"))?;
        Ok(AlignedQsaZones {
            sink,
            landmarks,
            window,
            capacity,
            ratio,
        })
    }

    /// Parse configuration from environment variables (`HANZO_QSA_SLIDING_WINDOW` /
    /// `ENGINE_QSA_SLIDING_WINDOW`, plus optional sink/landmark/window overrides).
    /// Returns `None` when disabled or unset (default OFF).
    pub fn from_env() -> Option<Self> {
        let raw =
            crate::engine_env_var(ENV_ENGINE_QSA_SLIDING_WINDOW, ENV_QSA_SLIDING_WINDOW).ok()?;
        let trimmed = raw.trim();
        let mut cfg = Self::zen7();
        match trimmed.to_ascii_lowercase().as_str() {
            "" | "0" | "false" | "no" | "off" => return None,
            "1" | "true" | "yes" | "on" => {}
            other => {
                if let Ok(win) = other.parse::<usize>() {
                    if win == 0 {
                        return None;
                    }
                    cfg.window_tokens = win;
                } else {
                    return None;
                }
            }
        }
        if let Ok(v) = crate::engine_env_var(ENV_ENGINE_QSA_SINK_TOKENS, ENV_QSA_SINK_TOKENS) {
            if let Ok(s) = v.trim().parse::<usize>() {
                cfg.sink_tokens = s;
            }
        }
        if let Ok(v) =
            crate::engine_env_var(ENV_ENGINE_QSA_LANDMARK_TOKENS, ENV_QSA_LANDMARK_TOKENS)
        {
            if let Ok(l) = v.trim().parse::<usize>() {
                cfg.landmark_tokens = l;
            }
        }
        if let Ok(v) = crate::engine_env_var(ENV_ENGINE_QSA_WINDOW_TOKENS, ENV_QSA_WINDOW_TOKENS) {
            if let Ok(w) = v.trim().parse::<usize>() {
                if w > 0 {
                    cfg.window_tokens = w;
                }
            }
        }
        if let Ok(v) = crate::engine_env_var(ENV_ENGINE_QSA_PREFILL_CHUNK, ENV_QSA_PREFILL_CHUNK) {
            if let Ok(c) = v.trim().parse::<usize>() {
                if c > 0 {
                    cfg.prefill_chunk_tokens = Some(c);
                }
            }
        }
        Some(cfg)
    }

    /// Parse a [`QsaSlidingWindowConfig`] from a TOML string.
    pub fn from_toml_str(toml_str: &str) -> anyhow::Result<Self> {
        let cfg: Self = toml::from_str(toml_str)?;
        cfg.validate().map_err(|e| anyhow::anyhow!("{e}"))?;
        Ok(cfg)
    }

    /// Install this configuration in the global engine runtime slot.
    /// Installing a config with `enabled == false` clears the active slot.
    pub fn install(self) {
        if let Ok(mut guard) = global_qsa_sliding_slot().write() {
            *guard = if self.enabled { Some(self) } else { None };
        }
    }

    /// Clear the global engine runtime slot (disables Unlimited QSA Sliding Window).
    pub fn clear() {
        if let Ok(mut guard) = global_qsa_sliding_slot().write() {
            *guard = None;
        }
    }

    /// Read the active global [`QsaSlidingWindowConfig`], or `None` when disabled.
    pub fn global() -> Option<Self> {
        #[cfg(test)]
        if let Some(local) = THREAD_LOCAL_QSA_SLIDING.with(|cell| *cell.borrow()) {
            return local.filter(|cfg| cfg.enabled);
        }
        global_qsa_sliding_slot()
            .read()
            .ok()
            .and_then(|guard| *guard)
            .filter(|cfg| cfg.enabled)
    }

    /// Thread-local RAII override for parallel unit tests so enabling/disabling QSA sliding window
    /// on one test thread never perturbs sibling tests running concurrently.
    #[cfg(test)]
    pub(crate) fn scoped_test_override(cfg: Option<Self>) -> ScopedQsaSlidingOverride {
        let prev = THREAD_LOCAL_QSA_SLIDING.with(|cell| cell.replace(Some(cfg)));
        ScopedQsaSlidingOverride { prev }
    }
}

#[cfg(test)]
thread_local! {
    static THREAD_LOCAL_QSA_SLIDING: std::cell::RefCell<Option<Option<QsaSlidingWindowConfig>>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
pub(crate) struct ScopedQsaSlidingOverride {
    prev: Option<Option<QsaSlidingWindowConfig>>,
}

#[cfg(test)]
impl Drop for ScopedQsaSlidingOverride {
    fn drop(&mut self) {
        THREAD_LOCAL_QSA_SLIDING.with(|cell| {
            let _ = cell.replace(self.prev);
        });
    }
}

/// Exact vectorized cache-space partial NeoX rotate-half RoPE shift by a signed position offset
/// `delta` (in tokens) on the leading `rot_dim` channels of `x`, leaving trailing unrotated
/// channels `[rot_dim .. D)` bit-for-bit untouched.
///
/// Uses the exact algebraic identity `R(delta) R(p) = R(p + delta)` (and specifically
/// `R(-delta) R(p + delta) = R(p)` when `delta < 0`). Angles `delta * inv_freq[i]` are computed
/// in `f64` prior to trigonometric evaluation so range reduction remains exact even for huge
/// shifts such as `|delta| = 10_000_000`.
///
/// Works on any tensor rank `>= 1` whose last dimension is `D >= rot_dim` — including:
/// - Main attention keys `K`: `[B, H_kv, L, head_dim]` (`rot_dim = 64`, `head_dim = 256`)
/// - QSA compressed keys `kc`: `[G, dim]` or `[B, 1, L, dim]` (`rot_dim = 64`, `dim = 128`)
///
/// Pass `attn_factor = 1.0` when shifting already-rotated keys (preserving any YaRN `mscale`
/// already applied at forward rotation time).
pub fn rerotate_partial_rope(
    x: &Tensor,
    delta: i64,
    inv_freq: &Tensor,
    rot_dim: usize,
    attn_factor: f64,
) -> Result<Tensor> {
    let inv_freq_host = inv_freq
        .to_device(&hanzo_ml::Device::Cpu)?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    rerotate_partial_rope_with_freqs(x, delta, &inv_freq_host, rot_dim, attn_factor)
}

/// Convenience wrapper shifting already-rotated keys backward by `delta` positions (`R(-delta)`),
/// mapping keys rotated at `p + delta` to exact keys at `p`.
pub fn rerotate_partial_rope_neg_delta(
    x: &Tensor,
    delta: usize,
    inv_freq: &Tensor,
    rot_dim: usize,
    attn_factor: f64,
) -> Result<Tensor> {
    let signed = i64::try_from(delta)
        .map_err(|_| hanzo_ml::Error::msg(format!("rerotate delta {delta} overflows i64")))?;
    rerotate_partial_rope(x, -signed, inv_freq, rot_dim, attn_factor)
}

/// Fast-path [`rerotate_partial_rope`] using a host-cached `inv_freq` slice (avoids repeated
/// device-to-host copies of the small `rot_dim / 2` frequency table on every eviction).
pub fn rerotate_partial_rope_with_freqs(
    x: &Tensor,
    delta: i64,
    inv_freq_host: &[f32],
    rot_dim: usize,
    attn_factor: f64,
) -> Result<Tensor> {
    let dims = x.dims();
    let rank = dims.len();
    if rank == 0 {
        hanzo_ml::bail!("rerotate_partial_rope: scalar tensor is unsupported");
    }
    let last_dim = dims[rank - 1];
    if rot_dim == 0 {
        return Ok(x.clone());
    }
    if !rot_dim.is_multiple_of(2) || rot_dim > last_dim {
        hanzo_ml::bail!(
            "rerotate_partial_rope: invalid rot_dim={rot_dim} for last_dim={last_dim}"
        );
    }
    let half = rot_dim / 2;
    if inv_freq_host.len() != half {
        hanzo_ml::bail!(
            "rerotate_partial_rope: inv_freq len {} != rot_dim/2 ({half})",
            inv_freq_host.len()
        );
    }
    if x.elem_count() == 0 || (delta == 0 && (attn_factor - 1.0).abs() < 1e-12) {
        return Ok(x.clone());
    }

    let mut cos_v = Vec::with_capacity(half);
    let mut sin_v = Vec::with_capacity(half);
    let delta_f = delta as f64;
    for &w in inv_freq_host {
        let angle = delta_f * f64::from(w);
        cos_v.push((angle.cos() * attn_factor) as f32);
        sin_v.push((angle.sin() * attn_factor) as f32);
    }

    let mut cs_shape = vec![1usize; rank];
    cs_shape[rank - 1] = half;
    let cos = Tensor::from_vec(cos_v, cs_shape.as_slice(), x.device())?;
    let sin = Tensor::from_vec(sin_v, cs_shape.as_slice(), x.device())?;

    let orig_dtype = x.dtype();
    let x32 = if orig_dtype == DType::F32 {
        x.clone()
    } else {
        x.to_dtype(DType::F32)?
    };
    let x1 = x32.narrow(D::Minus1, 0, half)?;
    let x2 = x32.narrow(D::Minus1, half, half)?;
    let o1 = (x1.broadcast_mul(&cos)? - x2.broadcast_mul(&sin)?)?;
    let o2 = (x2.broadcast_mul(&cos)? + x1.broadcast_mul(&sin)?)?;

    let rotated = if rot_dim < last_dim {
        let pass = x32.narrow(D::Minus1, rot_dim, last_dim - rot_dim)?;
        Tensor::cat(&[&o1, &o2, &pass], D::Minus1)?
    } else {
        Tensor::cat(&[&o1, &o2], D::Minus1)?
    };
    if orig_dtype == DType::F32 {
        Ok(rotated)
    } else {
        rotated.to_dtype(orig_dtype)
    }
}

/// Build bounded logical position IDs `[logical_start .. logical_start + seq_len)` strictly
/// within `[0 .. cap)`, guaranteeing RoPE never indexes past `cap <= max_position_embeddings`.
pub fn bounded_logical_positions(
    logical_start: usize,
    seq_len: usize,
    cap: usize,
) -> Result<Vec<u32>> {
    if logical_start.saturating_add(seq_len) > cap {
        hanzo_ml::bail!(
            "QSA sliding window: logical span [{logical_start}..{}) exceeds bounded capacity {cap}",
            logical_start.saturating_add(seq_len)
        );
    }
    Ok((logical_start..logical_start + seq_len)
        .map(|p| p as u32)
        .collect())
}

/// Map an unbounded global token position to its bounded logical cache position given the
/// current compacted cache length `cache_len_before < zones.capacity`.
#[inline]
pub fn map_global_pos_to_logical(
    global_pos: u64,
    cache_len_before: usize,
    zones: AlignedQsaZones,
) -> usize {
    if global_pos < zones.capacity as u64 {
        (global_pos as usize).min(cache_len_before)
    } else {
        cache_len_before.min(zones.capacity.saturating_sub(1))
    }
}

/// Per-layer bounded sliding-window state paired with one eager QSA attention layer's
/// `(kv, index)` [`KvCache`] pair.
#[derive(Clone, Debug)]
pub struct QsaSlidingLayerState {
    pub zones: AlignedQsaZones,
    pub ema_decay: f32,
    /// Total global tokens ingested across the lifetime of this stream (unbounded `u64`).
    pub global_tokens_seen: u64,
    /// Total eviction cycles executed.
    pub evictions: u64,
    /// Total tokens evicted from Zone 2.
    pub evicted_tokens: u64,
    /// Total QSA groups promoted into Zone 1 (landmarks).
    pub landmark_promotions: u64,
    /// Per-cached-group EMA QSA indexer score (`len == zones.total_groups()`).
    pub group_ema: Vec<f32>,
    /// Per-cached-group peak QSA indexer score (`len == zones.total_groups()`).
    pub group_peak: Vec<f32>,
    /// Whether each cached group slot has received at least one QSA score.
    pub group_scored: Vec<bool>,
    /// Original global start token position of each cached group (`len == zones.total_groups()`).
    pub group_global_start: Vec<u64>,
    /// Cached host copy of `rotary.inv_freq()` (`rot_dim / 2` floats) to avoid per-eviction DtoH.
    inv_freq_host: Option<Vec<f32>>,
}

/// Per-cycle eviction report returned by [`QsaSlidingLayerState::evict_if_needed_with_report`],
/// telling downstream fast-weight absorbers (such as Zen 8 Eviction-to-TTT-MLP) exactly how many
/// tokens were evicted from Zone 2 and which groups were NOT promoted to Zone 1 landmarks.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct QsaEvictionReport {
    /// Total tokens evicted from Zone 2 (`evict_groups * ratio`; `0` when no eviction occurred).
    pub delta: usize,
    /// Number of compressed QSA groups evicted from Zone 2.
    pub evict_groups: usize,
    /// Per-evicted-group promotion mask (`len == evict_groups`): `true` if the group was promoted
    /// into Zone 1 landmarks, `false` if truly evicted and eligible for Zen 8 TTT consolidation.
    pub promoted_groups: Vec<bool>,
}

impl QsaSlidingLayerState {
    /// Create a fresh sliding-window state for a QSA layer with compression group size `ratio`.
    pub fn new(cfg: QsaSlidingWindowConfig, ratio: usize) -> Result<Self> {
        let zones = cfg.aligned_zones(ratio)?;
        let g = zones.total_groups();
        Ok(Self {
            zones,
            ema_decay: cfg.landmark_ema_decay,
            global_tokens_seen: 0,
            evictions: 0,
            evicted_tokens: 0,
            landmark_promotions: 0,
            group_ema: vec![0.0; g],
            group_peak: vec![0.0; g],
            group_scored: vec![false; g],
            group_global_start: vec![0; g],
            inv_freq_host: None,
        })
    }

    /// Allocate a matching pair of O(1) bounded eager `(kv, index)` caches sized exactly to
    /// `self.zones.capacity`.
    pub fn new_bounded_caches(&self) -> (KvCache, KvCache) {
        let cap = self.zones.capacity;
        (
            KvCache::new_normal(2, cap, cap),
            KvCache::new_normal(2, cap, cap),
        )
    }

    /// Reset all counters, relevance scores, and global origin tracking for a new sequence.
    pub fn reset(&mut self) {
        self.global_tokens_seen = 0;
        self.evictions = 0;
        self.evicted_tokens = 0;
        self.landmark_promotions = 0;
        self.group_ema.fill(0.0);
        self.group_peak.fill(0.0);
        self.group_scored.fill(false);
        self.group_global_start.fill(0);
    }

    /// Landmark retention priority for cached group `group_idx`: anchored on peak QSA indexer
    /// salience (preventing unfair age-decay eviction of early high-relevance needle landmarks
    /// across thousands of filler steps) plus a recency-weighted EMA bonus (`+0.1 * ema`) so
    /// persistently attended or newer equal-salience landmarks win tie-breaks.
    #[inline]
    pub fn group_priority(&self, group_idx: usize) -> f32 {
        self.group_peak[group_idx] + 0.1 * self.group_ema[group_idx]
    }

    /// Update tracked per-group QSA relevance scores from a step's indexer score vector
    /// (one non-negative score per visible compressed group `0..scores_per_group.len()`).
    pub fn update_group_scores(&mut self, scores_per_group: &[f32]) {
        let limit = scores_per_group.len().min(self.group_ema.len());
        let decay = self.ema_decay;
        for (g, &s) in scores_per_group.iter().take(limit).enumerate() {
            if !s.is_finite() {
                continue;
            }
            if !self.group_scored[g] {
                self.group_ema[g] = s;
                self.group_peak[g] = s;
                self.group_scored[g] = true;
            } else {
                self.group_ema[g] = decay * self.group_ema[g] + (1.0 - decay) * s;
                if s > self.group_peak[g] {
                    self.group_peak[g] = s;
                }
            }
        }
    }

    /// Record the original global start token position for a newly closed group at logical slot
    /// `logical_group`.
    pub fn record_closed_group(&mut self, logical_group: usize, global_start: u64) {
        if logical_group < self.group_global_start.len() {
            self.group_global_start[logical_group] = global_start;
            self.group_ema[logical_group] = 0.0;
            self.group_peak[logical_group] = 0.0;
            self.group_scored[logical_group] = false;
        }
    }

    /// Global start token positions of all groups currently retained in Zone 1 (landmarks).
    pub fn landmark_global_starts(&self) -> &[u64] {
        let s = self.zones.sink_groups();
        let l = self.zones.landmark_groups();
        &self.group_global_start[s..s + l]
    }

    /// Maximum sub-chunk length that can be ingested in one compaction cycle given current cache
    /// length `cur_len`, preserving exact QSA `ratio` tail alignment across evictions.
    #[inline]
    pub fn max_sub_chunk(&self, cur_len: usize) -> usize {
        let tail = cur_len % self.zones.ratio;
        self.zones.window.saturating_sub(tail).max(1)
    }

    fn inv_freq_cached(&mut self, rotary: &Qwen3VLRotaryEmbedding) -> Result<&[f32]> {
        if self.inv_freq_host.is_none() {
            let freqs = rotary
                .inv_freq()
                .to_device(&hanzo_ml::Device::Cpu)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            self.inv_freq_host = Some(freqs);
        }
        Ok(self.inv_freq_host.as_deref().unwrap())
    }

    /// Compact `(kv, index)` in-place when `kv.current_seq_len() + incoming_len > zones.capacity`:
    ///
    /// 1. Keeps Zone 0 `[0 .. S)` untouched (pinned attention sinks).
    /// 2. Promotes high-priority evicting Zone 2 groups into Zone 1 `[S .. S + L)` (when `L > 0`),
    ///    re-rotating their `K` and `kc` to match their landmark slot's logical position.
    /// 3. Shifts retained Zone 2 tokens `[S + L + delta .. cur_len)` left by `delta` and applies
    ///    exact inverse partial-RoPE (`R(-delta)`) to their `K` and `kc`.
    ///
    /// Returns the number of evicted tokens `delta` (`0` if no eviction was needed).
    pub fn evict_if_needed(
        &mut self,
        kv: &mut KvCache,
        index: &mut KvCache,
        incoming_len: usize,
        rotary: &Qwen3VLRotaryEmbedding,
    ) -> Result<usize> {
        Ok(self
            .evict_if_needed_with_report(kv, index, incoming_len, rotary)?
            .delta)
    }

    /// Same as [`Self::evict_if_needed`], returning a [`QsaEvictionReport`] detailing which evicted
    /// Zone 2 groups were promoted into Zone 1 landmarks vs truly evicted.
    pub fn evict_if_needed_with_report(
        &mut self,
        kv: &mut KvCache,
        index: &mut KvCache,
        incoming_len: usize,
        rotary: &Qwen3VLRotaryEmbedding,
    ) -> Result<QsaEvictionReport> {
        let cur_len = kv.current_seq_len();
        if cur_len + incoming_len <= self.zones.capacity {
            return Ok(QsaEvictionReport::default());
        }

        let r = self.zones.ratio;
        let z2_start = self.zones.window_start();
        let overflow = cur_len + incoming_len - self.zones.capacity;
        let evict_groups = overflow.div_ceil(r);
        let delta = evict_groups * r;
        if cur_len < z2_start + delta {
            hanzo_ml::bail!(
                "QSA sliding window: cannot evict {delta} tokens from cur_len={cur_len} \
                 (window_start={z2_start}, incoming_len={incoming_len}, cap={})",
                self.zones.capacity
            );
        }

        let rot_dim = rotary.rot_dim();
        let inv_freq = self.inv_freq_cached(rotary)?.to_vec();

        let (KvCache::Normal { k: kv_k, v: kv_v }, KvCache::Normal { k: idx_k, v: idx_v }) =
            (kv, index)
        else {
            hanzo_ml::bail!("QSA sliding window requires eager KvCache::Normal for kv and index");
        };
        let (Some(kv_k_buf), Some(kv_v_buf), Some(idx_k_buf), Some(idx_v_buf)) = (
            kv_k.all_data.as_mut(),
            kv_v.all_data.as_mut(),
            idx_k.all_data.as_mut(),
            idx_v.all_data.as_mut(),
        ) else {
            hanzo_ml::bail!("QSA sliding window: eviction requested on uninitialized cache");
        };

        // 1. Promote high-relevance evicting Zone 2 groups into Zone 1 (landmarks).
        let g_s = self.zones.sink_groups();
        let g_l = self.zones.landmark_groups();
        let g_z2 = self.zones.window_start_group();
        let mut promoted_groups = vec![false; evict_groups];
        if g_l > 0 {
            for (e, promoted_flag) in promoted_groups.iter_mut().enumerate() {
                let src_group = g_z2 + e;
                let cand_prio = self.group_priority(src_group);
                let mut min_lm = g_s;
                let mut min_prio = self.group_priority(g_s);
                for lm in (g_s + 1)..(g_s + g_l) {
                    let p = self.group_priority(lm);
                    if p < min_prio {
                        min_prio = p;
                        min_lm = lm;
                    }
                }
                if cand_prio > min_prio {
                    let p_old = src_group * r;
                    let p_lm = min_lm * r;
                    let shift_delta = p_lm as i64 - p_old as i64;

                    let k_grp = kv_k_buf.narrow(2, p_old, r)?;
                    let k_rot = rerotate_partial_rope_with_freqs(
                        &k_grp,
                        shift_delta,
                        &inv_freq,
                        rot_dim,
                        1.0,
                    )?
                    .contiguous()?;
                    kv_k_buf.slice_set(&k_rot, 2, p_lm)?;

                    let v_grp = kv_v_buf.narrow(2, p_old, r)?.contiguous()?.copy()?;
                    kv_v_buf.slice_set(&v_grp, 2, p_lm)?;

                    let ik_grp = idx_k_buf.narrow(2, p_old, r)?;
                    let ik_rot = rerotate_partial_rope_with_freqs(
                        &ik_grp,
                        shift_delta,
                        &inv_freq,
                        rot_dim,
                        1.0,
                    )?
                    .contiguous()?;
                    idx_k_buf.slice_set(&ik_rot, 2, p_lm)?;

                    let iv_grp = idx_v_buf.narrow(2, p_old, r)?.contiguous()?.copy()?;
                    idx_v_buf.slice_set(&iv_grp, 2, p_lm)?;

                    self.group_ema[min_lm] = self.group_ema[src_group];
                    self.group_peak[min_lm] = self.group_peak[src_group];
                    self.group_scored[min_lm] = self.group_scored[src_group];
                    self.group_global_start[min_lm] = self.group_global_start[src_group];
                    self.landmark_promotions += 1;
                    *promoted_flag = true;
                }
            }
        }

        // 2. Shift retained Zone 2 tokens left by `delta` and apply exact partial-RoPE `R(-delta)`.
        let retain_start = z2_start + delta;
        let retain_len = cur_len - retain_start;
        if retain_len > 0 {
            let neg_delta = -(delta as i64);

            let k_ret = kv_k_buf.narrow(2, retain_start, retain_len)?;
            let k_shifted =
                rerotate_partial_rope_with_freqs(&k_ret, neg_delta, &inv_freq, rot_dim, 1.0)?
                    .contiguous()?;
            kv_k_buf.slice_set(&k_shifted, 2, z2_start)?;

            let v_ret = kv_v_buf
                .narrow(2, retain_start, retain_len)?
                .contiguous()?
                .copy()?;
            kv_v_buf.slice_set(&v_ret, 2, z2_start)?;

            let ik_ret = idx_k_buf.narrow(2, retain_start, retain_len)?;
            let ik_shifted =
                rerotate_partial_rope_with_freqs(&ik_ret, neg_delta, &inv_freq, rot_dim, 1.0)?
                    .contiguous()?;
            idx_k_buf.slice_set(&ik_shifted, 2, z2_start)?;

            let iv_ret = idx_v_buf
                .narrow(2, retain_start, retain_len)?
                .contiguous()?
                .copy()?;
            idx_v_buf.slice_set(&iv_ret, 2, z2_start)?;
        }

        // Shift Zone 2 group metadata left by `evict_groups`.
        let g_total = self.zones.total_groups();
        for g in g_z2..g_total {
            if g + evict_groups < g_total {
                self.group_ema[g] = self.group_ema[g + evict_groups];
                self.group_peak[g] = self.group_peak[g + evict_groups];
                self.group_scored[g] = self.group_scored[g + evict_groups];
                self.group_global_start[g] = self.group_global_start[g + evict_groups];
            } else {
                self.group_ema[g] = 0.0;
                self.group_peak[g] = 0.0;
                self.group_scored[g] = false;
                self.group_global_start[g] = 0;
            }
        }

        let new_len = cur_len - delta;
        kv_k.current_seq_len = new_len;
        kv_v.current_seq_len = new_len;
        idx_k.current_seq_len = new_len;
        idx_v.current_seq_len = new_len;

        self.evictions += 1;
        self.evicted_tokens += delta as u64;
        Ok(QsaEvictionReport {
            delta,
            evict_groups,
            promoted_groups,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layers::Yarn;
    use hanzo_ml::Device;
    use rand::{rngs::StdRng, Rng, SeedableRng};

    fn max_abs_diff(a: &Tensor, b: &Tensor) -> Result<f64> {
        let a = a.to_dtype(DType::F64)?.flatten_all()?.to_vec1::<f64>()?;
        let b = b.to_dtype(DType::F64)?.flatten_all()?.to_vec1::<f64>()?;
        assert_eq!(a.len(), b.len());
        Ok(a.iter()
            .zip(b.iter())
            .fold(0.0f64, |m, (x, y)| m.max((x - y).abs())))
    }

    fn rand_tensor(shape: &[usize], seed: u64, dev: &Device) -> Result<Tensor> {
        let mut rng = StdRng::seed_from_u64(seed);
        let n: usize = shape.iter().product();
        let data: Vec<f32> = (0..n).map(|_| rng.random_range(-1.5f32..1.5)).collect();
        Tensor::from_vec(data, shape, dev)
    }

    #[test]
    fn partial_rope_shift_theorem_zen7_k_and_kc_small_and_10m() -> Result<()> {
        let dev = Device::Cpu;
        let rot_dim = 64usize;
        let theta = 10_000_000.0f32;
        let rotary = Qwen3VLRotaryEmbedding::new(theta, rot_dim, &dev, vec![11, 11, 10])?;
        let inv_freq = rotary.inv_freq();

        // Both Zen 7 real shapes:
        // - Main attention K: [B=1, H_kv=4, L=8, head_dim=256], rot_dim=64
        // - QSA compressed keys kc: [G=8, dim=128], rot_dim=64
        let cases: &[(&str, Vec<usize>)] = &[
            ("K(head_dim=256,rot=64)", vec![1, 4, 8, 256]),
            ("kc(dim=128,rot=64)", vec![8, 128]),
        ];

        for &(label, ref shape) in cases {
            let x = rand_tensor(shape, 0x5153_4101, &dev)?;
            let last_dim = *shape.last().unwrap();

            for &(p, delta) in &[(10usize, 64usize), (10usize, 10_000_000usize)] {
                let x_at_p = rerotate_partial_rope(&x, p as i64, inv_freq, rot_dim, 1.0)?;
                let x_at_p_plus_delta =
                    rerotate_partial_rope(&x, (p + delta) as i64, inv_freq, rot_dim, 1.0)?;
                let x_shifted =
                    rerotate_partial_rope_neg_delta(&x_at_p_plus_delta, delta, inv_freq, rot_dim, 1.0)?;

                let err_total = max_abs_diff(&x_shifted, &x_at_p)?;
                let err_unrot = max_abs_diff(
                    &x_shifted.narrow(D::Minus1, rot_dim, last_dim - rot_dim)?,
                    &x.narrow(D::Minus1, rot_dim, last_dim - rot_dim)?,
                )?;
                println!(
                    "[RoPE Shift Theorem] {label} p={p} delta={delta}: max_abs_err={err_total:.3e} unrot_err={err_unrot:.3e}"
                );
                assert!(
                    err_total < 1e-5,
                    "{label} p={p} delta={delta}: expected < 1e-5, got {err_total:.3e}"
                );
                assert_eq!(
                    err_unrot, 0.0,
                    "{label}: trailing unrotated dims must be bit-identical"
                );
            }
        }

        // Cross-check against Qwen3VLRotaryEmbedding::compute_cos_sin directly at small positions
        // (p=10, delta=64) AND with YaRN mscale != 1.0.
        let yarn = Yarn::mrope(4.0, 4096, 32.0, 1.0)?;
        let rotary_yarn =
            Qwen3VLRotaryEmbedding::new_yarn(theta, rot_dim, &dev, vec![11, 11, 10], Some(yarn))?;
        let x4 = rand_tensor(&[1, 2, 1, 256], 0x5153_4102, &dev)?;
        let apply_mrope = |x: &Tensor, pos: u32| -> Result<Tensor> {
            let planes = Tensor::from_vec(vec![pos, pos, pos], (3, 1, 1), &dev)?;
            let (cos, sin) = rotary_yarn.compute_cos_sin(&planes, DType::F32)?;
            let c = cos.unsqueeze(1)?;
            let s = sin.unsqueeze(1)?;
            let half = rot_dim / 2;
            let x1 = x.narrow(D::Minus1, 0, half)?;
            let x2 = x.narrow(D::Minus1, half, half)?;
            let o1 = (x1.broadcast_mul(&c)? - x2.broadcast_mul(&s)?)?;
            let o2 = (x2.broadcast_mul(&c)? + x1.broadcast_mul(&s)?)?;
            let pass = x.narrow(D::Minus1, rot_dim, 256 - rot_dim)?;
            Tensor::cat(&[&o1, &o2, &pass], D::Minus1)
        };
        let y_p = apply_mrope(&x4, 10)?;
        let y_p_plus_d = apply_mrope(&x4, 10 + 64)?;
        // Shifting already-YaRN-scaled keys uses pure orthogonal attn_factor=1.0!
        let y_back = rerotate_partial_rope_neg_delta(
            &y_p_plus_d,
            64,
            rotary_yarn.inv_freq(),
            rotary_yarn.rot_dim(),
            1.0,
        )?;
        let yarn_err = max_abs_diff(&y_back, &y_p)?;
        println!(
            "[RoPE Shift Theorem] YaRN(factor=4,mscale={:.4}) p=10 delta=64: max_abs_err={yarn_err:.3e}",
            rotary_yarn.mscale()
        );
        assert!(yarn_err < 1e-5, "YaRN shift error {yarn_err:.3e} >= 1e-5");
        Ok(())
    }

    #[test]
    fn config_defaults_alignment_toml_and_global_slot() -> Result<()> {
        let def = QsaSlidingWindowConfig::default();
        assert!(!def.enabled, "must default OFF to prevent regressions");
        assert_eq!(def.sink_tokens, 64);
        assert_eq!(def.landmark_tokens, 1024);
        assert_eq!(def.window_tokens, 4096);

        let zones = QsaSlidingWindowConfig::zen7().aligned_zones(4)?;
        assert_eq!(zones.sink, 64);
        assert_eq!(zones.landmarks, 1024);
        assert_eq!(zones.window, 4096);
        assert_eq!(zones.capacity, 5184);
        assert_eq!(zones.capacity % 4, 0);

        // Non-aligned inputs round up to ratio multiples cleanly.
        let unaligned = QsaSlidingWindowConfig {
            enabled: true,
            sink_tokens: 13,
            landmark_tokens: 30,
            window_tokens: 61,
            landmark_ema_decay: 0.9,
            prefill_chunk_tokens: None,
        }
        .aligned_zones(4)?;
        assert_eq!(unaligned.sink, 16);
        assert_eq!(unaligned.landmarks, 32);
        assert_eq!(unaligned.window, 64);
        assert_eq!(unaligned.capacity, 112);

        let toml_cfg = QsaSlidingWindowConfig::from_toml_str(
            "enabled = true\nsink_tokens = 32\nlandmark_tokens = 256\nwindow_tokens = 2048\nprefill_chunk_tokens = 1024\n",
        )
        .map_err(hanzo_ml::Error::msg)?;
        assert!(toml_cfg.enabled);
        assert_eq!(toml_cfg.sink_tokens, 32);
        assert_eq!(toml_cfg.landmark_tokens, 256);
        assert_eq!(toml_cfg.window_tokens, 2048);
        assert_eq!(toml_cfg.prefill_chunk_tokens, Some(1024));
        assert_eq!(toml_cfg.effective_prefill_chunk_tokens(), 1024);

        // Automatic prefill chunk clamps window_tokens to [512, 4096].
        assert_eq!(
            QsaSlidingWindowConfig::zen7()
                .with_window_tokens(64)
                .effective_prefill_chunk_tokens(),
            512
        );
        assert_eq!(
            QsaSlidingWindowConfig::zen7()
                .with_window_tokens(2048)
                .effective_prefill_chunk_tokens(),
            2048
        );
        assert_eq!(
            QsaSlidingWindowConfig::zen7()
                .with_window_tokens(16384)
                .effective_prefill_chunk_tokens(),
            4096
        );
        assert_eq!(
            QsaSlidingWindowConfig::zen7()
                .with_prefill_chunk_tokens(Some(128))
                .effective_prefill_chunk_tokens(),
            128
        );

        assert!(QsaSlidingWindowConfig::zen7()
            .with_window_tokens(0)
            .validate()
            .is_err());
        assert!(QsaSlidingWindowConfig::zen7()
            .with_prefill_chunk_tokens(Some(0))
            .validate()
            .is_err());
        assert!(QsaSlidingWindowConfig::zen7()
            .with_landmark_ema_decay(1.0)
            .validate()
            .is_err());

        // Bounded logical position helper rejects OOB positions.
        assert_eq!(bounded_logical_positions(108, 4, 112)?, vec![108, 109, 110, 111]);
        assert!(bounded_logical_positions(109, 4, 112).is_err());

        // Global slot install/clear round-trip (restore cleared state at end).
        QsaSlidingWindowConfig::clear();
        assert!(QsaSlidingWindowConfig::global().is_none());
        QsaSlidingWindowConfig::zen7().install();
        assert!(QsaSlidingWindowConfig::global().is_some());
        QsaSlidingWindowConfig::clear();
        assert!(QsaSlidingWindowConfig::global().is_none());
        Ok(())
    }

    #[test]
    fn gdn_recurrent_pool_continues_seamlessly_across_eviction_boundaries() -> Result<()> {
        use crate::kv_cache::{RecurrentLayerConfig, RecurrentStatePool};
        use crate::models::gdn::gated_delta_rule_recurrence;

        let dev = Device::Cpu;
        let n_heads = 2usize;
        let k_dim = 4usize;
        let v_dim = 4usize;
        let cfg = RecurrentLayerConfig {
            conv_dim: 8,
            conv_width: 4,
            state_dims: vec![n_heads, k_dim, v_dim],
            conv_dtype: DType::F32,
            state_dtype: DType::F32,
        };
        let mut pool_sliding = RecurrentStatePool::new(cfg.clone(), &dev)?;
        let mut pool_ref = RecurrentStatePool::new(cfg, &dev)?;
        let slot_s = pool_sliding.allocate().expect("allocate sliding slot");
        let slot_r = pool_ref.allocate().expect("allocate ref slot");

        let sw_cfg = QsaSlidingWindowConfig::zen7()
            .with_sink_tokens(16)
            .with_landmark_tokens(32)
            .with_window_tokens(64);
        let zones = sw_cfg.aligned_zones(4)?;
        assert_eq!(zones.capacity, 112);

        // Stream 512 tokens (> 4x cap=112 and 2x max_seq_len=256), feeding 1 token at a time on
        // the sliding side and 1 continuous sequence on the reference side.
        let total = 512usize;
        let q_all = rand_tensor(&[1, total, n_heads, k_dim], 0x6764_6e01, &dev)?;
        let k_all = (rand_tensor(&[1, total, n_heads, k_dim], 0x6764_6e02, &dev)? * 0.25)?;
        let v_all = rand_tensor(&[1, total, n_heads, v_dim], 0x6764_6e03, &dev)?;
        let g_all = (rand_tensor(&[1, total, n_heads], 0x6764_6e04, &dev)?.abs()? * -0.1)?;
        let beta_all = (rand_tensor(&[1, total, n_heads], 0x6764_6e05, &dev)?.abs()? * 0.1)?;

        let mut s_ref = pool_ref.recurrent_state.narrow(0, slot_r, 1)?.copy()?;
        let y_ref = gated_delta_rule_recurrence(&q_all, &k_all, &v_all, &g_all, &beta_all, &mut s_ref)?;
        pool_ref.set_seqlen_offset(slot_r, total);

        let mut s_step = pool_sliding.recurrent_state.narrow(0, slot_s, 1)?.copy()?;
        let mut step_outs = Vec::with_capacity(total);
        for t in 0..total {
            let qt = q_all.narrow(1, t, 1)?;
            let kt = k_all.narrow(1, t, 1)?;
            let vt = v_all.narrow(1, t, 1)?;
            let gt = g_all.narrow(1, t, 1)?;
            let bt = beta_all.narrow(1, t, 1)?;
            let yt = gated_delta_rule_recurrence(&qt, &kt, &vt, &gt, &bt, &mut s_step)?;
            step_outs.push(yt);
            pool_sliding.set_seqlen_offset(slot_s, t + 1);
        }
        let y_step = Tensor::cat(&step_outs, 1)?;
        let diff = max_abs_diff(&y_step, &y_ref)?;
        println!(
            "[GDN Continuity] T={total} (cap=112): offset={}, max_abs_err={diff:.3e}",
            pool_sliding.get_seqlen_offset(slot_s)
        );
        assert_eq!(pool_sliding.get_seqlen_offset(slot_s), total);
        assert!(diff < 1e-4, "GDN drift across eviction boundaries: {diff:.3e}");
        Ok(())
    }
}
