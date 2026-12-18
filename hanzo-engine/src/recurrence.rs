//! Recurrent multi-pass execution of a contiguous layer span ("loop in the middle").
//!
//! A decoder runs `prelude | span | coda`. With `T` passes the span runs `T` times over the same
//! tokens: pass 0 is the stock network; pass `p >= 1` re-enters the span from the prelude's output
//! (the *anchor*) and the previous pass's exit state, through a [`Mixer`].
//!
//! The model owns norms, attention, residuals and recurrent state. This module owns what is the
//! same for every model:
//!
//! - [`Passes`]: the request parameter (`1`, `2`, `3`, `auto`) and its resolution.
//! - [`Unroll`]: the cache layout. Pass 0 uses the stock layer indices; pass `p >= 1` gets its own
//!   bank of cache layers appended after them, so each pass keeps independent KV and recurrent
//!   state and no token is ever inserted twice into one cache.
//! - [`Mixer`]: how a pass enters the span, what it carries into individual layers, and any
//!   router bias. [`LowRank`] is the generic single-stream mixer.
//! - [`run`]: the pass loop. With one pass it calls the layers and nothing else: the mixer, its
//!   norms included, is bypassed, so `T = 1` is bit-exact with a model that has no recurrence.

use hanzo_ml::{DType, Device, Result, Tensor, D};
use serde::{Deserialize, Serialize};

use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

/// Default relative L2 state shift (`||s_p - s_{p-1}|| / ||s_p||`) at or below which
/// `passes="auto"` halts early on prefill. Overridable via `ENGINE_ZEN7_AUTO_HALT_DELTA_RMS`.
pub const DEFAULT_AUTO_HALT_DELTA_RMS: f32 = 0.08;

/// Active convergence threshold for `passes="auto"` early-exit halting.
pub fn auto_halt_threshold() -> f32 {
    std::env::var("ENGINE_ZEN7_AUTO_HALT_DELTA_RMS")
        .ok()
        .and_then(|v| v.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(DEFAULT_AUTO_HALT_DELTA_RMS)
}

/// Whether `reasoning_effort` implicitly selects a multi-pass loop count when explicit `passes`
/// is omitted. Defaults to `true` on looped Zen 7 checkpoints (`low=1, medium=2, high=3, xhigh=9`,
/// clamped to the server's max passes); opt out with `ENGINE_ZEN7_EFFORT_LOOPS=0`.
pub fn effort_loops_enabled() -> bool {
    std::env::var("ENGINE_ZEN7_EFFORT_LOOPS")
        .ok()
        .map(|v| {
            !matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "0" | "false" | "no" | "off"
            )
        })
        .unwrap_or(true)
}

/// Pass cap for `passes="auto"`: defaults to the checkpoint's trained pass count (clamped to
/// `1..=max`) so auto early-exit never overshoots into untrained extrapolated passes unless
/// explicitly raised via `ENGINE_ZEN7_AUTO_MAX_PASSES`.
pub fn auto_max_passes(trained: usize, max: usize) -> usize {
    let ceiling = max.max(1);
    let default_cap = trained.clamp(1, ceiling);
    std::env::var("ENGINE_ZEN7_AUTO_MAX_PASSES")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&n| n >= 1)
        .map(|n| n.min(ceiling))
        .unwrap_or(default_cap)
}

/// Per-lap observability statistics for one pass of a looped span.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct LapStat {
    /// 0-indexed pass number (`0` = stock span pass, `1..` = recurrent refinement laps).
    pub pass: usize,
    /// Mean relative L2 state shift `||s_p - s_{p-1}||_2 / (||s_p||_2 + eps)` (`None` for pass 0).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub delta_rms: Option<f32>,
    /// Mean cosine similarity between `s_{p-1}` and `s_p` (`None` for pass 0).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cosine_sim: Option<f32>,
    /// Cumulative wall-clock duration spent in this pass across all observed steps (ms).
    pub duration_ms: f32,
}

/// Canonical lowercase backend identifier for a `hanzo_ml::Device`.
pub fn device_backend_name(dev: &Device) -> &'static str {
    if dev.is_cuda() {
        "cuda"
    } else if dev.is_metal() {
        "metal"
    } else if dev.is_rocm() {
        "rocm"
    } else if dev.is_vulkan() {
        "vulkan"
    } else if dev.is_cpu() {
        "cpu"
    } else {
        "unknown"
    }
}

/// Request-scoped per-lap loop telemetry attached to `Usage` and surfaced in `timings.loop`.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct LoopTelemetry {
    /// Execution backend that served the request (`"cuda"`, `"metal"`, `"rocm"`, `"vulkan"`, `"cpu"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub backend: Option<String>,
    /// The most passes the request may run: the fixed count, or the Auto ceiling.
    pub passes_requested: usize,
    /// Whether the request asked for `passes="auto"` (the requested mode).
    pub auto: bool,
    /// The depth the sequence runs at after the last step: `passes_requested` for a fixed
    /// request, what Auto settled on after a halt.
    pub passes_selected: usize,
    /// Laps the last forward step executed.
    pub passes_executed: usize,
    /// Whether `passes="auto"` halted before reaching `passes_requested`.
    pub halted_early: bool,
    /// Explicit reason the recurrent loop exited or settled at `passes_selected`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exit_reason: Option<String>,
    /// Convergence threshold used when `auto == true`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub halt_threshold: Option<f32>,
    /// The `delta_rms` observed on the lap that triggered an Auto halt.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub halt_delta_rms: Option<f32>,
    /// Number of trained passes in the attached loop checkpoint (e.g. `3`; passes above this are
    /// fixed-point extrapolations).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trained_passes: Option<usize>,
    /// Number of forward steps (prefill + decode) aggregated into `laps`.
    pub steps: usize,
    /// Aggregated per-lap metrics (pass 0..passes_executed).
    pub laps: Vec<LapStat>,
    /// Conservative selective `L=1 -> L=2` adaptive escalation record when invoked.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selective_escalation: Option<crate::models::zen7_loop::EscalationTelemetryRecord>,
}

impl LoopTelemetry {
    /// Merge one forward step's lap trace into this request's cumulative telemetry.
    pub fn merge_step(
        &mut self,
        step: &StepLapTrace,
        requested: usize,
        selected: usize,
        auto: bool,
    ) {
        if self.steps == 0 {
            self.passes_requested = requested;
            self.auto = auto;
            self.halt_threshold = step.halt_threshold;
            self.trained_passes = step.trained_passes;
        } else if self.trained_passes.is_none() {
            self.trained_passes = step.trained_passes;
        }
        self.passes_selected = selected;
        self.passes_executed = step.passes_executed;
        if step.halted_early && self.halt_delta_rms.is_none() {
            self.halt_delta_rms = step.laps.last().and_then(|l| l.delta_rms);
        }
        self.halted_early |= step.halted_early;
        self.exit_reason = Some(
            if auto && self.halted_early {
                "auto_converged_delta_rms"
            } else if auto {
                "auto_cap_reached"
            } else if self.passes_requested <= 1 {
                "single_pass_default"
            } else {
                "fixed_depth"
            }
            .to_string(),
        );
        let prev_steps = self.steps as f32;
        self.steps += 1;
        let new_steps = self.steps as f32;

        for lap in &step.laps {
            if let Some(existing) = self.laps.iter_mut().find(|l| l.pass == lap.pass) {
                existing.duration_ms += lap.duration_ms;
                if let Some(d) = lap.delta_rms {
                    existing.delta_rms = Some(match existing.delta_rms {
                        Some(prev) => (prev * prev_steps + d) / new_steps,
                        None => d,
                    });
                }
                if let Some(c) = lap.cosine_sim {
                    existing.cosine_sim = Some(match existing.cosine_sim {
                        Some(prev) => (prev * prev_steps + c) / new_steps,
                        None => c,
                    });
                }
            } else {
                self.laps.push(lap.clone());
            }
        }
        self.laps.sort_by_key(|l| l.pass);
    }
}

/// Single forward-step lap trace emitted by [`run_observed`] and consumed by `finish_forward_step`.
#[derive(Clone, Debug, Default)]
pub struct StepLapTrace {
    pub passes_requested: usize,
    pub passes_executed: usize,
    pub halted_early: bool,
    pub halt_threshold: Option<f32>,
    pub trained_passes: Option<usize>,
    pub laps: Vec<LapStat>,
}

/// Process-wide Prometheus counters for looped execution and adaptive halting.
pub struct LapMetrics {
    laps_executed: AtomicU64,
    auto_requests: AtomicU64,
    auto_halted_early: AtomicU64,
    auto_laps_saved: AtomicU64,
}

pub static LAP_METRICS: LapMetrics = LapMetrics {
    laps_executed: AtomicU64::new(0),
    auto_requests: AtomicU64::new(0),
    auto_halted_early: AtomicU64::new(0),
    auto_laps_saved: AtomicU64::new(0),
};

impl LapMetrics {
    pub fn record_laps(&self, n: u64) {
        self.laps_executed.fetch_add(n, Ordering::Relaxed);
    }

    pub fn record_auto_request(&self) {
        self.auto_requests.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_early_halt(&self, laps_saved: u64) {
        self.auto_halted_early.fetch_add(1, Ordering::Relaxed);
        self.auto_laps_saved
            .fetch_add(laps_saved, Ordering::Relaxed);
    }

    /// `[laps_executed, auto_requests, auto_halted_early, auto_laps_saved]`.
    pub fn snapshot(&self) -> [u64; 4] {
        [
            self.laps_executed.load(Ordering::Relaxed),
            self.auto_requests.load(Ordering::Relaxed),
            self.auto_halted_early.load(Ordering::Relaxed),
            self.auto_laps_saved.load(Ordering::Relaxed),
        ]
    }
}

thread_local! {
    static STEP_AUTO_HALT: Cell<bool> = const { Cell::new(false) };
    static STEP_OBSERVE: Cell<bool> = const { Cell::new(true) };
    static STEP_LAP_TRACE: RefCell<Option<StepLapTrace>> = const { RefCell::new(None) };
}

/// RAII guard that disables per-lap host readbacks (`state_convergence`) during CUDA graph
/// capture so stream capture never fails on DtoH scalar syncs, restoring the prior state on drop.
pub(crate) struct CaptureObserveGuard {
    prev_observe: bool,
    prev_auto_halt: bool,
}

impl Drop for CaptureObserveGuard {
    fn drop(&mut self) {
        STEP_OBSERVE.with(|c| c.set(self.prev_observe));
        STEP_AUTO_HALT.with(|c| c.set(self.prev_auto_halt));
    }
}

/// Suppress host-side lap convergence observations and auto-halting for the duration of a CUDA
/// graph capture call.
pub(crate) fn suppress_observation_for_capture() -> CaptureObserveGuard {
    let prev_observe = STEP_OBSERVE.with(|c| c.replace(false));
    let prev_auto_halt = STEP_AUTO_HALT.with(|c| c.replace(false));
    CaptureObserveGuard {
        prev_observe,
        prev_auto_halt,
    }
}

/// Whether per-lap host convergence observations (`delta_rms`, `cosine_sim`) are permitted in the
/// current forward step (`false` during CUDA graph capture).
pub(crate) fn step_observe() -> bool {
    STEP_OBSERVE.with(|c| c.get())
}

/// Configure whether the current forward step allows `passes="auto"` convergence early exit,
/// clearing any stale trace from a prior step.
pub(crate) fn begin_step_observation(allow_auto_halt: bool) {
    STEP_AUTO_HALT.with(|c| c.set(allow_auto_halt));
    STEP_OBSERVE.with(|c| c.set(true));
    STEP_LAP_TRACE.with(|t| *t.borrow_mut() = None);
}

/// Whether the current forward step may halt early under `passes="auto"`.
pub(crate) fn step_auto_halt() -> bool {
    STEP_AUTO_HALT.with(|c| c.get())
}

/// Store the current forward step's lap trace for `finish_forward_step`.
pub(crate) fn record_step_trace(trace: StepLapTrace) {
    STEP_LAP_TRACE.with(|t| *t.borrow_mut() = Some(trace));
}

/// Take the current forward step's lap trace (and reset auto-halt flag).
pub(crate) fn take_step_trace() -> Option<StepLapTrace> {
    STEP_AUTO_HALT.with(|c| c.set(false));
    STEP_LAP_TRACE.with(|t| t.borrow_mut().take())
}

static SERVED: AtomicUsize = AtomicUsize::new(0);

/// The pass count a server serves by default and at most (`--num-loops`); 0 leaves it to the
/// environment.
pub fn serve_passes(n: usize) {
    SERVED.store(n, Ordering::Relaxed);
}

pub(crate) fn served_passes() -> Option<usize> {
    Some(SERVED.load(Ordering::Relaxed)).filter(|n| *n > 0)
}

/// Decoder-layer executions, in layer-tokens (one layer over one token), by where they ran and what
/// the layer is. Counted where the layers run, so a pass a batch's other row asked for is counted.
pub struct Work {
    counts: [AtomicU64; 4],
}

/// Where a layer ran: the stock network, or a pass of a looped span beyond the first.
#[derive(Clone, Copy)]
pub enum Where {
    Stock = 0,
    Extra = 2,
}

/// What a layer is, for its cost: linear-attention and attention layers differ.
#[derive(Clone, Copy)]
pub enum Kind {
    Recurrent = 0,
    Attention = 1,
}

pub static WORK: Work = Work {
    counts: [
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
    ],
};

impl Work {
    pub fn add(&self, at: Where, kind: Kind, layer_tokens: u64) {
        self.counts[at as usize + kind as usize].fetch_add(layer_tokens, Ordering::Relaxed);
    }

    /// `[stock recurrent, stock attention, extra-pass recurrent, extra-pass attention]`.
    pub fn snapshot(&self) -> [u64; 4] {
        std::array::from_fn(|i| self.counts[i].load(Ordering::Relaxed))
    }
}

/// RMS epsilon of [`rms_match`].
pub const RMS_EPS: f64 = 1e-6;

/// The `passes` request parameter.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "PassesRepr", into = "PassesRepr")]
pub enum Passes {
    Count(usize),
    /// A confidence probe picks the count per request. Not available yet.
    Auto,
}

#[derive(Serialize, Deserialize)]
#[serde(untagged)]
enum PassesRepr {
    Count(usize),
    Word(String),
}

impl TryFrom<PassesRepr> for Passes {
    type Error = String;
    fn try_from(r: PassesRepr) -> std::result::Result<Self, String> {
        match r {
            PassesRepr::Count(n) => Ok(Self::Count(n)),
            PassesRepr::Word(w) => w.parse(),
        }
    }
}

impl From<Passes> for PassesRepr {
    fn from(p: Passes) -> Self {
        match p {
            Passes::Count(n) => Self::Count(n),
            Passes::Auto => Self::Word("auto".into()),
        }
    }
}

impl Passes {
    /// Implicit loop pass count derived from `reasoning_effort` when a request does not specify
    /// an explicit `passes` override:
    /// - `none` / `off` / `minimal` / `low` -> `1`
    /// - `medium` -> `2` (clamped to `max_passes`)
    /// - `high` -> `3` (clamped to `max_passes`)
    /// - `xhigh` / `max` / `extra high` -> `max_passes` (up to 9x)
    pub fn from_reasoning_effort(effort: &str, max_passes: usize) -> Option<usize> {
        let cap = max_passes.max(1);
        match effort.trim().to_ascii_lowercase().as_str() {
            "none" | "off" | "minimal" | "low" => Some(1),
            "medium" => Some(2.min(cap)),
            "high" => Some(3.min(cap)),
            "xhigh" | "max" | "extra high" | "extra_high" => Some(cap),
            _ => None,
        }
    }
}

impl std::str::FromStr for Passes {
    type Err = String;
    fn from_str(s: &str) -> std::result::Result<Self, String> {
        match s.trim() {
            "auto" => Ok(Self::Auto),
            n => n
                .parse::<usize>()
                .map(Self::Count)
                .map_err(|_| format!("`passes` must be 1..=9 or `auto`, got `{s}`")),
        }
    }
}

/// What a loaded model allows: the pass count it uses when a request names none, and the most it
/// holds cache for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    pub default: usize,
    pub max: usize,
}

impl Limits {
    /// Resolve `(request, reasoning_effort)` with explicit trained-pass ceiling and opt-in policy.
    ///
    /// Precedence:
    /// 1. Explicit `passes` (`Some(Passes::Count(n))` or `Some(Passes::Auto)`) always overrides.
    ///    `Passes::Auto` caps at `auto_max_passes(trained_passes, self.max)` so auto mode stays
    ///    within the trained range (e.g. 1..=3) unless explicitly raised.
    /// 2. Otherwise, when `allow_effort_loops` is true (default ON; `ENGINE_ZEN7_EFFORT_LOOPS=0` opts out) and
    ///    `self.max > 1`, map `reasoning_effort` implicitly.
    /// 3. Otherwise, fall back to `self.default`.
    pub fn resolve_request_with_policy(
        &self,
        request: Option<Passes>,
        reasoning_effort: Option<&str>,
        trained_passes: Option<usize>,
        allow_effort_loops: bool,
    ) -> std::result::Result<(usize, bool), String> {
        match request {
            Some(Passes::Auto) => Ok((
                auto_max_passes(trained_passes.unwrap_or(self.max), self.max),
                true,
            )),
            Some(Passes::Count(n)) if (1..=self.max).contains(&n) => Ok((n, false)),
            Some(Passes::Count(n)) => Err(format!(
                "passes={n} is outside 1..={}: this server holds cache for {} pass(es)",
                self.max, self.max
            )),
            None => {
                if allow_effort_loops && self.max > 1 {
                    if let Some(implicit) =
                        reasoning_effort.and_then(|e| Passes::from_reasoning_effort(e, self.max))
                    {
                        return Ok((implicit, false));
                    }
                }
                Ok((self.default, false))
            }
        }
    }

    /// Resolve `(request, reasoning_effort)` using process env opt-in (`ENGINE_ZEN7_EFFORT_LOOPS`).
    pub fn resolve_request_with_effort(
        &self,
        request: Option<Passes>,
        reasoning_effort: Option<&str>,
    ) -> std::result::Result<(usize, bool), String> {
        self.resolve_request_with_policy(request, reasoning_effort, None, effort_loops_enabled())
    }

    /// Resolve `request` into `(passes_budget, is_auto)`.
    pub fn resolve_request(
        &self,
        request: Option<Passes>,
    ) -> std::result::Result<(usize, bool), String> {
        self.resolve_request_with_policy(request, None, None, false)
    }

    /// The pass count of a request: `request` or the default, within `1..=max`.
    pub fn resolve(&self, request: Option<Passes>) -> std::result::Result<usize, String> {
        self.resolve_request(request).map(|(n, _)| n)
    }
}

/// The cache layout of a looped span: `layers` decoder layers, the span `start..end`, and `passes`
/// passes. Pass 0 keeps the stock indices; pass `p` caches its span layers at
/// `layers + (p - 1) * (end - start) + (l - start)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Unroll {
    pub layers: usize,
    pub start: usize,
    pub end: usize,
    pub passes: usize,
}

impl Unroll {
    pub fn new(layers: usize, start: usize, end: usize, passes: usize) -> Result<Self> {
        if start >= end || end > layers {
            hanzo_ml::bail!("looped span {start}..{end} does not fit {layers} layers");
        }
        if passes == 0 {
            hanzo_ml::bail!("a looped model holds at least one pass");
        }
        Ok(Self {
            layers,
            start,
            end,
            passes,
        })
    }

    pub fn width(&self) -> usize {
        self.end - self.start
    }

    /// Cache layers in all: the stock layers and one bank per extra pass.
    pub fn total(&self) -> usize {
        self.layers + (self.passes - 1) * self.width()
    }

    /// The cache layer of decoder layer `l` on pass `p`.
    pub fn cache(&self, l: usize, p: usize) -> usize {
        if p == 0 || !(self.start..self.end).contains(&l) {
            l
        } else {
            self.layers + (p - 1) * self.width() + (l - self.start)
        }
    }

    /// The cache layers of the decoder layers `keep` selects, in cache order: the stock layers,
    /// then each extra pass's span layers.
    pub fn expand(&self, keep: &dyn Fn(usize) -> bool) -> Vec<usize> {
        let mut out: Vec<usize> = (0..self.layers).filter(|&l| keep(l)).collect();
        for p in 1..self.passes {
            out.extend(
                (self.start..self.end)
                    .filter(|&l| keep(l))
                    .map(|l| self.cache(l, p)),
            );
        }
        out
    }
}

/// How passes `p >= 1` differ from the stock pass.
pub trait Mixer: Send + Sync {
    /// Passes the mixer has weights for.
    fn passes(&self) -> usize;

    /// The span's input on pass `p >= 1`, from the anchor (pass 0's span input) and `prev`, the
    /// exit state of pass `p - 1`.
    fn enter(&self, anchor: &Tensor, prev: &Tensor, pass: usize) -> Result<Tensor>;

    /// What pass `p >= 1` mixes into the state `h` before `layer`, from `prev`; `None` when
    /// `layer` takes nothing.
    fn carry(
        &self,
        _layer: usize,
        _h: &Tensor,
        _prev: &Tensor,
        _pass: usize,
    ) -> Result<Option<Tensor>> {
        Ok(None)
    }

    /// Bias `[experts]` added to `layer`'s router logits on pass `p >= 1`.
    fn router_bias(&self, _layer: usize, _pass: usize) -> Option<&Tensor> {
        None
    }

    /// Optional pass-0 hidden-state confidence probe (e.g. calibrated Layer-27 ridge + Platt
    /// scaling). Under `Passes::Auto` at prefill-end (`halt_threshold.is_some()`), returning
    /// `Ok(Some(false))` halts cleanly after `pass == 0` (`L=1` default, zero pass-1 compute and
    /// zero KV/GDN cache skew); returning `Ok(Some(true))` escalates to `L=2`; `Ok(None)` defers
    /// to standard `delta_rms` convergence early-exit.
    fn probe_should_escalate(&self, _exit_state: &Tensor) -> Result<Option<bool>> {
        Ok(None)
    }
}

/// One layer call of [`run`].
pub struct Call<'a> {
    /// Decoder layer, whose weights run.
    pub layer: usize,
    pub pass: usize,
    /// Cache layer the call reads and writes ([`Unroll::cache`]).
    pub cache: usize,
    pub bias: Option<&'a Tensor>,
    /// The first layer of the pass.
    pub first: bool,
}

/// Compute `(delta_rms, cosine_sim)` between the last token's hidden state of `prev` and `curr`.
///
/// `delta_rms = ||curr - prev||_2 / (||curr||_2 + eps)` and
/// `cosine_sim = <prev, curr> / (||prev||_2 * ||curr||_2 + eps)`.
pub fn state_convergence(prev: &Tensor, curr: &Tensor) -> Result<(f32, f32)> {
    let slice_last = |t: &Tensor| -> Result<Tensor> {
        let dims = t.dims();
        if dims.len() >= 2 && dims[1] > 1 {
            t.narrow(1, dims[1] - 1, 1)?
                .to_dtype(DType::F32)?
                .flatten_all()
        } else {
            t.to_dtype(DType::F32)?.flatten_all()
        }
    };
    let a = slice_last(prev)?;
    let b = slice_last(curr)?;
    let diff = (&b - &a)?;
    let diff_sq = diff.sqr()?.sum_all()?.to_scalar::<f32>()?;
    let a_sq = a.sqr()?.sum_all()?.to_scalar::<f32>()?;
    let b_sq = b.sqr()?.sum_all()?.to_scalar::<f32>()?;
    let dot = (&a * &b)?.sum_all()?.to_scalar::<f32>()?;
    let eps = 1e-6f32;
    let delta_rms = diff_sq.max(0.0).sqrt() / (b_sq.max(0.0).sqrt() + eps);
    let denom = a_sq.max(0.0).sqrt() * b_sq.max(0.0).sqrt() + eps;
    let cosine_sim = (dot / denom).clamp(-1.0, 1.0);
    Ok((delta_rms, cosine_sim))
}

/// Runs the span for up to `passes` passes from `anchor`, collecting per-lap timing and state
/// convergence (`delta_rms`, `cosine_sim`) and halting early when `halt_threshold` is met.
///
/// With `passes == 1` only pass 0 runs and no convergence reduction is performed.
pub fn run_observed(
    mixer: Option<&dyn Mixer>,
    unroll: &Unroll,
    passes: usize,
    anchor: Tensor,
    halt_threshold: Option<f32>,
    observe: bool,
    mut layer: impl FnMut(Call<'_>, Tensor) -> Result<Tensor>,
) -> Result<(Vec<Tensor>, StepLapTrace)> {
    if passes == 0 || passes > unroll.passes {
        hanzo_ml::bail!("{passes} pass(es) requested; {} are cached", unroll.passes);
    }
    let mut states: Vec<Tensor> = Vec::with_capacity(passes);
    let mut laps: Vec<LapStat> = Vec::with_capacity(passes);
    let mut halted_early = false;

    for pass in 0..passes {
        let t0 = Instant::now();
        let mut h = if pass == 0 {
            anchor.clone()
        } else {
            let Some(m) = mixer else {
                hanzo_ml::bail!("{passes} passes requested but the model has no mixer");
            };
            if pass >= m.passes() {
                hanzo_ml::bail!("the mixer holds {} pass(es), not {passes}", m.passes());
            }
            m.enter(&anchor, &states[pass - 1], pass)?
        };
        for l in unroll.start..unroll.end {
            let mut bias = None;
            if pass > 0 {
                let m = mixer.expect("mixer checked above");
                if let Some(mixed) = m.carry(l, &h, &states[pass - 1], pass)? {
                    h = mixed;
                }
                bias = m.router_bias(l, pass);
            }
            h = layer(
                Call {
                    layer: l,
                    pass,
                    cache: unroll.cache(l, pass),
                    bias,
                    first: l == unroll.start,
                },
                h,
            )?;
        }
        let (delta_rms, cosine_sim) = if pass > 0 && (observe || halt_threshold.is_some()) {
            let (d, c) = state_convergence(&states[pass - 1], &h)?;
            (Some(d), Some(c))
        } else {
            (None, None)
        };
        let duration_ms = t0.elapsed().as_secs_f32() * 1000.0;
        laps.push(LapStat {
            pass,
            delta_rms,
            cosine_sim,
            duration_ms,
        });
        states.push(h);
        LAP_METRICS.record_laps(1);

        if pass == 0 && halt_threshold.is_some() && passes > 1 {
            if let Some(m) = mixer {
                if m.probe_should_escalate(&states[0])? == Some(false) {
                    halted_early = true;
                    LAP_METRICS.record_early_halt((passes - 1) as u64);
                    break;
                }
            }
        }

        if pass > 0 {
            if let (Some(thresh), Some(d)) = (halt_threshold, delta_rms) {
                if d <= thresh && pass + 1 < passes {
                    halted_early = true;
                    LAP_METRICS.record_early_halt((passes - (pass + 1)) as u64);
                    break;
                }
            }
        }
    }

    let trace = StepLapTrace {
        passes_requested: passes,
        passes_executed: states.len(),
        halted_early,
        halt_threshold,
        trained_passes: None,
        laps,
    };
    Ok((states, trace))
}

/// Runs the span for `passes` passes from `anchor` and returns every pass's exit state.
///
/// `layer` runs one decoder layer. With `passes == 1` only `layer` is called, and the mixer is not
/// touched.
pub fn run(
    mixer: Option<&dyn Mixer>,
    unroll: &Unroll,
    passes: usize,
    anchor: Tensor,
    layer: impl FnMut(Call<'_>, Tensor) -> Result<Tensor>,
) -> Result<Vec<Tensor>> {
    run_observed(mixer, unroll, passes, anchor, None, false, layer).map(|(s, _)| s)
}

/// Per row `b` of `[b, ...]`, the state of pass `passes[b] - 1`. `states[p]` is pass `p`'s exit
/// state; every row's count is within `1..=states.len()`.
pub fn select(states: &[Tensor], passes: &[usize]) -> Result<Tensor> {
    let last = states.len();
    if passes.iter().any(|&p| p == 0 || p > last) {
        hanzo_ml::bail!("row pass counts {passes:?} outside 1..={last}");
    }
    if passes.iter().all(|&p| p == last) {
        return Ok(states[last - 1].clone());
    }
    let dev = states[0].device();
    let dims = states[0].dims().len();
    let mut out = states[0].clone();
    for (p, state) in states.iter().enumerate().skip(1) {
        let take: Vec<u8> = passes.iter().map(|&n| u8::from(n == p + 1)).collect();
        let mut shape = vec![1usize; dims];
        shape[0] = take.len();
        let mask = Tensor::from_vec(take, shape, dev)?.broadcast_as(state.shape())?;
        out = mask.where_cond(state, &out)?;
    }
    Ok(out)
}

/// `src` scaled so its RMS over the last axis equals `reference`'s, in f32.
pub fn rms_match(src: &Tensor, reference: &Tensor) -> Result<Tensor> {
    let rms =
        |t: &Tensor| -> Result<Tensor> { (t.sqr()?.mean_keepdim(D::Minus1)? + RMS_EPS)?.sqrt() };
    let src = src.to_dtype(DType::F32)?;
    let reference = reference.to_dtype(DType::F32)?;
    let scale = rms(&reference)?.broadcast_div(&rms(&src)?)?;
    src.broadcast_mul(&scale)
}

/// The generic mixer for single-stream models: with `h_p` the previous pass's exit state,
///
/// ```text
/// h_{p+1} = RMSMatch(h_p + g_p ⊙ B_p A_p h_p, h_p)
/// ```
///
/// `A_p` is `[rank, hidden]`, `B_p` is `[hidden, rank]` and `g_p` is `[hidden]`, one set per pass
/// `p >= 1`. The mixer carries nothing into individual layers.
pub struct LowRank {
    a: Vec<Tensor>,
    b: Vec<Tensor>,
    g: Vec<Tensor>,
}

impl LowRank {
    /// A mixer from per-pass factors and gates (`a[p - 1]`, `b[p - 1]`, `g[p - 1]` for pass `p`).
    pub fn new(a: Vec<Tensor>, b: Vec<Tensor>, g: Vec<Tensor>) -> Result<Self> {
        if a.len() != b.len() || a.len() != g.len() {
            hanzo_ml::bail!("low-rank mixer: factor and gate counts differ");
        }
        for ((a, b), g) in a.iter().zip(&b).zip(&g) {
            let (rank, hidden) = a.dims2()?;
            if b.dims2()? != (hidden, rank) || g.dims1()? != hidden {
                hanzo_ml::bail!(
                    "low-rank mixer: A {:?}, B {:?}, g {:?} do not agree",
                    a.dims(),
                    b.dims(),
                    g.dims()
                );
            }
        }
        Ok(Self { a, b, g })
    }

    /// Factors for training: `A` random, `B` and `g` zero. One factor is zero so the mixer starts
    /// as the identity; the other is not, so `B` has a gradient.
    pub fn init(
        hidden: usize,
        rank: usize,
        passes: usize,
        dtype: DType,
        device: &Device,
    ) -> Result<Self> {
        let std = 1.0 / (hidden as f64).sqrt();
        let extra = passes.saturating_sub(1);
        let a = (0..extra)
            .map(|_| Tensor::randn(0f32, std as f32, (rank, hidden), device)?.to_dtype(dtype))
            .collect::<Result<Vec<_>>>()?;
        let b = (0..extra)
            .map(|_| Tensor::zeros((hidden, rank), dtype, device))
            .collect::<Result<Vec<_>>>()?;
        let g = (0..extra)
            .map(|_| Tensor::zeros(hidden, dtype, device))
            .collect::<Result<Vec<_>>>()?;
        Self::new(a, b, g)
    }
}

impl Mixer for LowRank {
    fn passes(&self) -> usize {
        self.a.len() + 1
    }

    fn enter(&self, _anchor: &Tensor, prev: &Tensor, pass: usize) -> Result<Tensor> {
        let (a, b, g) = (&self.a[pass - 1], &self.b[pass - 1], &self.g[pass - 1]);
        let h = prev.to_dtype(DType::F32)?;
        let dims = h.dims().to_vec();
        let hidden = *dims.last().expect("hidden axis");
        let flat = h.reshape(((), hidden))?;
        let down = flat.matmul(&a.to_dtype(DType::F32)?.t()?)?;
        let up = down.matmul(&b.to_dtype(DType::F32)?.t()?)?;
        let delta = up
            .reshape(dims.as_slice())?
            .broadcast_mul(&g.to_dtype(DType::F32)?)?;
        rms_match(&(&h + delta)?, &h)?.to_dtype(prev.dtype())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t(v: &[f32], shape: &[usize]) -> Tensor {
        Tensor::from_vec(v.to_vec(), shape, &Device::Cpu).unwrap()
    }

    #[test]
    fn passes_parse_and_resolve() {
        assert_eq!("2".parse(), Ok(Passes::Count(2)));
        assert_eq!("auto".parse(), Ok(Passes::Auto));
        assert!("two".parse::<Passes>().is_err());
        assert_eq!(
            serde_json::from_str::<Passes>("3").unwrap(),
            Passes::Count(3)
        );
        assert_eq!(
            serde_json::from_str::<Passes>("\"auto\"").unwrap(),
            Passes::Auto
        );
        let lim = Limits { default: 1, max: 3 };
        assert_eq!(lim.resolve(None), Ok(1));
        assert_eq!(lim.resolve(Some(Passes::Count(3))), Ok(3));
        assert!(lim.resolve(Some(Passes::Count(4))).is_err());
        assert!(lim.resolve(Some(Passes::Count(0))).is_err());
        assert_eq!(lim.resolve_request(Some(Passes::Auto)), Ok((3, true)));
        assert_eq!(lim.resolve(Some(Passes::Auto)), Ok(3));
    }

    #[test]
    fn run_observed_tracks_convergence_and_halts_early_on_auto() {
        struct ConvergingMixer;
        impl Mixer for ConvergingMixer {
            fn passes(&self) -> usize {
                3
            }
            fn enter(&self, _anchor: &Tensor, prev: &Tensor, _p: usize) -> Result<Tensor> {
                Ok(prev.clone())
            }
        }
        let u = Unroll::new(4, 1, 3, 3).unwrap();
        let anchor = t(&[1.0, 2.0, 3.0, 4.0], &[1, 1, 4]);

        // Identity span -> pass 1 has delta_rms == 0.0 <= 0.08 -> halts after 2 passes (skipping pass 2).
        let (states, trace) = run_observed(
            Some(&ConvergingMixer),
            &u,
            3,
            anchor.clone(),
            Some(0.08),
            true,
            |_call, h| Ok(h),
        )
        .unwrap();
        assert_eq!(states.len(), 2);
        assert!(trace.halted_early);
        assert_eq!(trace.passes_requested, 3);
        assert_eq!(trace.passes_executed, 2);
        assert_eq!(trace.laps.len(), 2);
        assert!(trace.laps[0].delta_rms.is_none());
        let d1 = trace.laps[1].delta_rms.unwrap();
        let c1 = trace.laps[1].cosine_sim.unwrap();
        assert!(d1 < 1e-5, "expected near-zero delta_rms, got {d1}");
        assert!(c1 > 0.9999, "expected near-1 cosine_sim, got {c1}");

        // Without halt threshold, all 3 passes execute and telemetry aggregates cleanly.
        let (states_full, trace_full) = run_observed(
            Some(&ConvergingMixer),
            &u,
            3,
            anchor,
            None,
            true,
            |call, h| &h + (call.pass as f64 + 1.0) * 0.5,
        )
        .unwrap();
        assert_eq!(states_full.len(), 3);
        assert!(!trace_full.halted_early);
        assert_eq!(trace_full.laps.len(), 3);
        assert!(trace_full.laps[1].delta_rms.unwrap() > 0.05);
        assert!(trace_full.laps[2].delta_rms.unwrap() > 0.05);

        let mut agg = LoopTelemetry::default();
        agg.merge_step(&trace_full, 3, 3, false);
        agg.merge_step(&trace_full, 3, 3, false);
        assert_eq!(agg.steps, 2);
        assert_eq!(agg.passes_executed, 3);
        assert_eq!(agg.laps.len(), 3);
    }

    #[test]
    fn unroll_appends_one_bank_per_extra_pass() {
        let u = Unroll::new(8, 2, 6, 3).unwrap();
        assert_eq!(u.total(), 16);
        assert_eq!(u.cache(1, 2), 1);
        assert_eq!(u.cache(3, 0), 3);
        assert_eq!(u.cache(2, 1), 8);
        assert_eq!(u.cache(5, 1), 11);
        assert_eq!(u.cache(2, 2), 12);
        // attention at 1, 3, 7: stock layers first, then each pass's copy of layer 3
        assert_eq!(
            u.expand(&|l| l == 1 || l == 3 || l == 7),
            vec![1, 3, 7, 9, 13]
        );
        assert!(Unroll::new(8, 6, 6, 1).is_err());
    }

    struct Add;
    impl Mixer for Add {
        fn passes(&self) -> usize {
            3
        }
        fn enter(&self, anchor: &Tensor, prev: &Tensor, _p: usize) -> Result<Tensor> {
            anchor + prev
        }
    }

    #[test]
    fn one_pass_never_touches_the_mixer() {
        struct Boom;
        impl Mixer for Boom {
            fn passes(&self) -> usize {
                3
            }
            fn enter(&self, _: &Tensor, _: &Tensor, _: usize) -> Result<Tensor> {
                hanzo_ml::bail!("mixer ran")
            }
            fn carry(&self, _: usize, _: &Tensor, _: &Tensor, _: usize) -> Result<Option<Tensor>> {
                hanzo_ml::bail!("carry ran")
            }
        }
        let u = Unroll::new(4, 1, 3, 3).unwrap();
        let mut seen = vec![];
        let out = run(Some(&Boom), &u, 1, t(&[1.0], &[1]), |c, h| {
            seen.push((c.layer, c.pass, c.cache));
            h + 1.0
        })
        .unwrap();
        assert_eq!(seen, vec![(1, 0, 1), (2, 0, 2)]);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].to_vec1::<f32>().unwrap(), vec![3.0]);
    }

    #[test]
    fn passes_chain_through_the_mixer_and_banks() {
        let u = Unroll::new(4, 1, 3, 3).unwrap();
        let mut seen = vec![];
        let states = run(Some(&Add), &u, 3, t(&[1.0], &[1]), |c, h| {
            seen.push((c.layer, c.pass, c.cache));
            h * 2.0
        })
        .unwrap();
        // pass 0: 1 -> 4; pass 1: (1 + 4) -> 20; pass 2: (1 + 20) -> 84
        let v: Vec<f32> = states
            .iter()
            .map(|s| s.to_vec1::<f32>().unwrap()[0])
            .collect();
        assert_eq!(v, vec![4.0, 20.0, 84.0]);
        assert_eq!(
            seen,
            vec![
                (1, 0, 1),
                (2, 0, 2),
                (1, 1, 4),
                (2, 1, 5),
                (1, 2, 6),
                (2, 2, 7)
            ]
        );
        assert!(run(Some(&Add), &u, 4, t(&[1.0], &[1]), |_, h| Ok(h)).is_err());
    }

    #[test]
    fn select_takes_each_rows_own_pass() {
        let s = vec![
            t(&[1.0, 2.0, 3.0], &[3, 1]),
            t(&[10.0, 20.0, 30.0], &[3, 1]),
            t(&[100.0, 200.0, 300.0], &[3, 1]),
        ];
        let out = select(&s, &[1, 3, 2]).unwrap();
        assert_eq!(
            out.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            vec![1.0, 200.0, 30.0]
        );
        assert!(select(&s, &[0, 1, 1]).is_err());
        assert!(select(&s, &[1, 4, 1]).is_err());
    }

    #[test]
    fn low_rank_matches_the_formula() {
        // hidden 2, rank 1: A = [1, 1], B = [1, 0]^T, g = [0.5, 0.5]
        let a = t(&[1.0, 1.0], &[1, 2]);
        let b = t(&[1.0, 0.0], &[2, 1]);
        let g = t(&[0.5, 0.5], &[2]);
        let m = LowRank::new(vec![a], vec![b], vec![g]).unwrap();
        let prev = t(&[3.0, 4.0], &[1, 1, 2]);
        let out = m
            .enter(&prev, &prev, 1)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        // B A h = [7, 0]; h + g * that = [6.5, 4]; rescaled to h's rms
        let (x, y) = (6.5f64, 4.0f64);
        let want = ((25.0f64 / 2.0 + 1e-6) / ((x * x + y * y) / 2.0 + 1e-6)).sqrt();
        assert!((out[0] as f64 - x * want).abs() < 1e-5, "{out:?}");
        assert!((out[1] as f64 - y * want).abs() < 1e-5, "{out:?}");
    }

    #[test]
    fn low_rank_init_is_the_identity_with_a_live_gradient_path() {
        let m = LowRank::init(8, 2, 3, DType::F32, &Device::Cpu).unwrap();
        assert_eq!(m.passes(), 3);
        let prev = Tensor::randn(0f32, 1.0, (1, 4, 8), &Device::Cpu).unwrap();
        let out = m.enter(&prev, &prev, 1).unwrap();
        let diff = (out - &prev)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(diff < 1e-5, "{diff}");
        assert!(
            m.a[0]
                .abs()
                .unwrap()
                .sum_all()
                .unwrap()
                .to_scalar::<f32>()
                .unwrap()
                > 0.0
        );
        assert_eq!(
            m.b[0]
                .abs()
                .unwrap()
                .sum_all()
                .unwrap()
                .to_scalar::<f32>()
                .unwrap(),
            0.0
        );
    }

    #[test]
    fn reasoning_effort_is_opt_in_auto_caps_at_trained_and_explicit_overrides() {
        let lim9 = Limits { default: 1, max: 9 };

        // Default (allow_effort_loops = false): reasoning_effort does NOT silently add loop passes.
        assert_eq!(
            lim9.resolve_request_with_policy(None, Some("high"), Some(3), false),
            Ok((1, false))
        );
        assert_eq!(
            lim9.resolve_request_with_policy(None, Some("xhigh"), Some(3), false),
            Ok((1, false))
        );

        // Opt-in (allow_effort_loops = true): reasoning_effort maps cleanly.
        assert_eq!(
            lim9.resolve_request_with_policy(None, None, Some(3), true),
            Ok((1, false))
        );
        assert_eq!(
            lim9.resolve_request_with_policy(None, Some("low"), Some(3), true),
            Ok((1, false))
        );
        assert_eq!(
            lim9.resolve_request_with_policy(None, Some("medium"), Some(3), true),
            Ok((2, false))
        );
        assert_eq!(
            lim9.resolve_request_with_policy(
                None,
                Some(crate::request::ReasoningEffort::High.as_str()),
                Some(3),
                true
            ),
            Ok((3, false))
        );
        assert_eq!(
            lim9.resolve_request_with_policy(
                None,
                Some(crate::request::ReasoningEffort::XHigh.as_str()),
                Some(3),
                true
            ),
            Ok((9, false))
        );

        // Passes::Auto caps at trained passes (3) on a 9x server by default.
        assert_eq!(
            lim9.resolve_request_with_policy(Some(Passes::Auto), Some("low"), Some(3), false),
            Ok((3, true))
        );

        // Explicit passes always overrides both default and opt-in effort mapping; 10 is rejected.
        assert_eq!(
            lim9.resolve_request_with_policy(Some(Passes::Count(1)), Some("xhigh"), Some(3), true),
            Ok((1, false))
        );
        assert_eq!(
            lim9.resolve_request_with_policy(Some(Passes::Count(5)), Some("low"), Some(3), false),
            Ok((5, false))
        );
        assert_eq!(
            lim9.resolve_request_with_policy(Some(Passes::Count(9)), Some("low"), Some(3), false),
            Ok((9, false))
        );
        assert!(lim9
            .resolve_request_with_policy(Some(Passes::Count(10)), None, Some(3), false)
            .is_err());

        // Non-looped model (max=1) ignores implicit reasoning effort cleanly.
        let lim1 = Limits { default: 1, max: 1 };
        assert_eq!(
            lim1.resolve_request_with_policy(None, Some("xhigh"), None, true),
            Ok((1, false))
        );
        assert!(lim1
            .resolve_request_with_policy(Some(Passes::Count(2)), None, None, false)
            .is_err());
    }

    #[test]
    fn capture_guard_suppresses_observations_and_telemetry_preserves_requested_budget() {
        begin_step_observation(true);
        assert!(step_observe());
        assert!(step_auto_halt());
        {
            let _guard = suppress_observation_for_capture();
            assert!(!step_observe());
            assert!(!step_auto_halt());
        }
        assert!(step_observe());
        assert!(step_auto_halt());

        // Step 0 halts early at 2 of 9 requested; subsequent decode step runs 2.
        // passes_requested must preserve the original budget (9), not mutate to 2.
        let mut tel = LoopTelemetry::default();
        let step0 = StepLapTrace {
            passes_requested: 9,
            passes_executed: 2,
            halted_early: true,
            halt_threshold: Some(0.08),
            trained_passes: Some(3),
            laps: vec![
                LapStat {
                    pass: 0,
                    delta_rms: None,
                    cosine_sim: None,
                    duration_ms: 10.0,
                },
                LapStat {
                    pass: 1,
                    delta_rms: Some(0.05),
                    cosine_sim: Some(0.998),
                    duration_ms: 12.0,
                },
            ],
        };
        tel.merge_step(&step0, 9, 2, true);
        let step1 = StepLapTrace {
            passes_requested: 2,
            passes_executed: 2,
            halted_early: false,
            halt_threshold: None,
            trained_passes: Some(3),
            laps: vec![
                LapStat {
                    pass: 0,
                    delta_rms: None,
                    cosine_sim: None,
                    duration_ms: 8.0,
                },
                LapStat {
                    pass: 1,
                    delta_rms: Some(0.04),
                    cosine_sim: Some(0.999),
                    duration_ms: 9.0,
                },
            ],
        };
        tel.merge_step(&step1, 2, 2, true);
        assert_eq!(tel.passes_requested, 9);
        assert_eq!(tel.passes_selected, 2);
        assert_eq!(tel.passes_executed, 2);
        assert_eq!(tel.halt_delta_rms, Some(0.05));
        assert_eq!(tel.trained_passes, Some(3));
        assert!(tel.halted_early);
        assert_eq!(tel.steps, 2);
    }

    #[test]
    fn effort_loops_defaults_enabled_without_env_var() {
        // Default policy with ENGINE_ZEN7_EFFORT_LOOPS unset is enabled (true).
        if std::env::var_os("ENGINE_ZEN7_EFFORT_LOOPS").is_none() {
            assert!(effort_loops_enabled());
            let lim9 = Limits { default: 1, max: 9 };
            assert_eq!(
                lim9.resolve_request_with_effort(None, Some("low")),
                Ok((1, false))
            );
            assert_eq!(
                lim9.resolve_request_with_effort(None, Some("medium")),
                Ok((2, false))
            );
            assert_eq!(
                lim9.resolve_request_with_effort(None, Some("high")),
                Ok((3, false))
            );
            assert_eq!(
                lim9.resolve_request_with_effort(None, Some("xhigh")),
                Ok((9, false))
            );
        }
    }
}
