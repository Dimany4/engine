//! Statistical rigor and host-contention guarding for Zen 7 benchmarks and qualification harnesses.
//!
//! Pure Rust, zero external math crate dependencies. Provides:
//! - Exact 95% Wilson score confidence intervals ([`wilson_ci_95`]).
//! - Exact two-sided McNemar binomial p-values via log-gamma ([`mcnemar_exact_two_sided`]) that
//!   never overflow even at `b + c = 10_000`.
//! - Deterministic paired bootstrap 95% CIs on accuracy differences ([`paired_proportion_diff_ci_95`]).
//! - Paired Student's t-test and 95% CI on per-passage/token NLL deltas ([`paired_nll_t_test`]).
//! - Multi-replicate latency distributions ([`LatencyDistribution`]) quantifying median, IQR, p95,
//!   CV%, and trimmed mean to expose host-contention outliers.
//! - Linux `/proc/loadavg` + `/proc/meminfo` host contention snapshots ([`HostContentionSnapshot`])
//!   and per-stage contention records ([`StageContentionRecord`], [`HostContentionSummary`]).

use std::f64::consts::{LN_2, PI};

use serde::{Deserialize, Serialize};

/// Exact two-sided 95% standard normal quantile (`Phi^{-1}(0.975)`).
pub const Z_95: f64 = 1.959_963_984_540_054;

/// Default minimum available host RAM (in GiB) before flagging memory contention.
pub const DEFAULT_MIN_MEM_AVAILABLE_GIB: f64 = 24.0;

/// Default maximum 1-minute load average fraction of logical CPU cores before flagging CPU contention.
pub const DEFAULT_MAX_LOAD_PER_CORE: f64 = 0.75;

/// Confidence interval for a proportion or scalar difference.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ConfidenceInterval {
    pub mean: f64,
    pub lower: f64,
    pub upper: f64,
    pub half_width: f64,
}

/// Paired comparison between two binary outcome vectors `A` and `B` (`acc(A) - acc(B)`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PairedProportionDiff {
    pub n: usize,
    pub a_passed: usize,
    pub b_passed: usize,
    pub a_accuracy: f64,
    pub b_accuracy: f64,
    /// Point estimate `acc(A) - acc(B)`.
    pub diff: f64,
    /// Deterministic paired bootstrap 95% percentile CI on `acc(A) - acc(B)`.
    pub ci_95: ConfidenceInterval,
    pub both_pass: usize,
    /// Discordant count `b`: `A` passed and `B` failed.
    pub a_only: usize,
    /// Discordant count `c`: `A` failed and `B` passed.
    pub b_only: usize,
    pub both_fail: usize,
    /// Exact two-sided McNemar binomial p-value on discordant pairs `(a_only, b_only)`.
    pub mcnemar_p_two_sided: f64,
    pub n_boot: usize,
    pub seed: u64,
    pub significant_at_05: bool,
}

/// Paired t-test result on per-passage or per-token NLL values (`A - B`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PairedNllTTest {
    pub n: usize,
    pub df: usize,
    pub a_mean: f64,
    pub b_mean: f64,
    /// Mean of paired differences `a_i - b_i` (negative means `A` has lower / better NLL).
    pub mean_diff: f64,
    pub std_diff: f64,
    pub std_err: f64,
    pub t_stat: f64,
    pub t_crit_95: f64,
    pub p_value_two_sided: f64,
    pub ci_95: ConfidenceInterval,
    pub significant_at_05: bool,
}

/// Multi-replicate latency distribution quantifying jitter and host-contention outliers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LatencyDistribution {
    pub samples_ms: Vec<f64>,
    pub median_ms: f64,
    pub iqr_ms: f64,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub mean_ms: f64,
    pub std_ms: f64,
    pub cv_pct: f64,
    pub trimmed_mean_ms: f64,
}

/// Point-in-time Linux host load and memory pressure snapshot for contention guarding.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HostContentionSnapshot {
    pub timestamp_utc: String,
    pub cpu_cores: usize,
    pub load1: Option<f64>,
    pub load5: Option<f64>,
    pub load15: Option<f64>,
    pub load1_per_core: Option<f64>,
    pub mem_total_gib: Option<f64>,
    pub mem_available_gib: Option<f64>,
    pub swap_total_gib: Option<f64>,
    pub swap_used_gib: Option<f64>,
    pub max_loadavg_threshold: f64,
    pub min_mem_available_gib_threshold: f64,
    pub contention_detected: bool,
    pub warnings: Vec<String>,
}

/// Before/after host contention capture around a single benchmark stage.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StageContentionRecord {
    pub stage: String,
    pub before: HostContentionSnapshot,
    pub after: HostContentionSnapshot,
    pub contention_detected: bool,
    pub warnings: Vec<String>,
}

/// Structured validity status for latency, throughput, and wall-clock performance claims.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum PerformanceMeasurementStatus {
    /// No host contention was detected before or after any monitored stage.
    Valid,
    /// Host contention occurred before or after one or more stages; latency/throughput and
    /// wall-clock-matched claims are invalid, while deterministic greedy answer-quality
    /// diagnostics remain preserved in the receipt.
    InvalidMeasurement { reasons: Vec<String> },
    /// Receipt lacked host contention telemetry (e.g. legacy v2 receipt); performance claims are unverified.
    Unmonitored,
}

fn default_unmonitored_perf_status() -> PerformanceMeasurementStatus {
    PerformanceMeasurementStatus::Unmonitored
}

impl PerformanceMeasurementStatus {
    /// Returns `true` only when host contention was actively monitored and remained clean across all stages.
    pub fn is_valid(&self) -> bool {
        matches!(self, Self::Valid)
    }

    /// Returns `true` when host contention explicitly invalidated performance measurements.
    pub fn is_invalid(&self) -> bool {
        matches!(self, Self::InvalidMeasurement { .. })
    }

    /// Returns structured invalidation reasons (empty unless `InvalidMeasurement`).
    pub fn reasons(&self) -> &[String] {
        match self {
            Self::InvalidMeasurement { reasons } => reasons.as_slice(),
            Self::Valid | Self::Unmonitored => &[],
        }
    }
}

/// Run-level aggregation of host contention captures across all benchmark stages.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HostContentionSummary {
    pub any_contention_detected: bool,
    pub wall_clock_matched_tainted: bool,
    #[serde(default = "default_unmonitored_perf_status")]
    pub performance_status: PerformanceMeasurementStatus,
    pub peak_load1: Option<f64>,
    pub min_mem_available_gib: Option<f64>,
    pub contention_invariance_note: String,
    pub warnings: Vec<String>,
    pub stages: Vec<StageContentionRecord>,
}

/// Compile-time baked git SHA of the `hanzo-engine` crate (set by `hanzo-engine/build.rs`).
pub const BUILD_GIT_SHA: &str = match option_env!("HANZO_ENGINE_BUILD_GIT_SHA") {
    Some(v) => v,
    None => "unknown",
};

/// Compile-time baked git dirty status (`"true"`, `"false"`, or `"unknown"`).
pub const BUILD_GIT_DIRTY: &str = match option_env!("HANZO_ENGINE_BUILD_GIT_DIRTY") {
    Some(v) => v,
    None => "unknown",
};

/// Compile-time baked Cargo build profile (e.g. `"release"`, `"debug"`).
pub const BUILD_PROFILE: &str = match option_env!("HANZO_ENGINE_BUILD_PROFILE") {
    Some(v) => v,
    None => "unknown",
};

/// Compile-time baked `hanzo-ml` dependency revision parsed from workspace `Cargo.lock` / `Cargo.toml`.
pub const BUILD_HANZO_ML_DEP_REV: &str = match option_env!("HANZO_ML_DEP_REV") {
    Some(v) => v,
    None => "unknown",
};

/// Compute the path and streaming SHA-256 digest of the currently running executable
/// (`std::env::current_exe()`). Returns `(path, sha256_hex)` where either may be `None` if the
/// platform cannot resolve or open the binary.
pub fn current_exe_identity() -> (Option<String>, Option<String>) {
    use sha2::{Digest, Sha256};
    use std::io::Read;

    let Ok(raw_exe) = std::env::current_exe() else {
        return (None, None);
    };
    let exe_path = std::fs::canonicalize(&raw_exe).unwrap_or(raw_exe);
    let path_str = exe_path.display().to_string();

    // On Linux an upgrade may have replaced the path since this process
    // started. Open the kernel's reference to the original executable.
    #[cfg(target_os = "linux")]
    let source = std::path::Path::new("/proc/self/exe");
    #[cfg(not(target_os = "linux"))]
    let source = exe_path.as_path();

    let sha256 = std::fs::File::open(source).ok().and_then(|file| {
        let mut reader = std::io::BufReader::with_capacity(1024 * 1024, file);
        let mut hasher = Sha256::new();
        let mut buf = vec![0u8; 1024 * 1024];
        loop {
            match reader.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => hasher.update(&buf[..n]),
                Err(_) => return None,
            }
        }
        let digest = hasher.finalize();
        let mut hex = String::with_capacity(64);
        for b in digest {
            use std::fmt::Write as _;
            let _ = write!(&mut hex, "{b:02x}");
        }
        Some(hex)
    });

    (Some(path_str), sha256)
}

/// Immutable executable provenance baked into the compiled binary at build time,
/// paired with the SHA-256 digest of `std::env::current_exe()`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BuildProvenance {
    pub git_sha: String,
    pub git_dirty: Option<bool>,
    pub git_dirty_raw: String,
    pub build_profile: String,
    pub hanzo_ml_dep_rev: String,
    pub crate_version: String,
    #[serde(default)]
    pub executable_path: Option<String>,
    #[serde(default)]
    pub executable_sha256: Option<String>,
}

impl BuildProvenance {
    /// Read immutable provenance baked into the compiled executable via `option_env!()` and
    /// compute the SHA-256 digest of `std::env::current_exe()`.
    /// Never shells out to `git` at runtime.
    pub fn from_compile_env() -> Self {
        let git_dirty = match BUILD_GIT_DIRTY {
            "true" => Some(true),
            "false" => Some(false),
            _ => None,
        };
        let (executable_path, executable_sha256) = current_exe_identity();
        Self {
            git_sha: BUILD_GIT_SHA.to_string(),
            git_dirty,
            git_dirty_raw: BUILD_GIT_DIRTY.to_string(),
            build_profile: BUILD_PROFILE.to_string(),
            hanzo_ml_dep_rev: BUILD_HANZO_ML_DEP_REV.to_string(),
            crate_version: env!("CARGO_PKG_VERSION").to_string(),
            executable_path,
            executable_sha256,
        }
    }

    /// Compare an optional runtime working-directory git SHA against this executable's
    /// compile-time baked `git_sha`. Returns `(mismatch, warning)`.
    pub fn check_runtime_cwd_sha(&self, runtime_cwd_git_sha: Option<&str>) -> (bool, Option<String>) {
        match runtime_cwd_git_sha {
            Some(cwd_sha)
                if !cwd_sha.is_empty()
                    && cwd_sha != "unknown"
                    && self.git_sha != "unknown"
                    && cwd_sha != self.git_sha =>
            {
                (
                    true,
                    Some(format!(
                        "runtime CWD git SHA ({cwd_sha}) differs from compiled executable git SHA ({})",
                        self.git_sha
                    )),
                )
            }
            _ => (false, None),
        }
    }
}

/// Aggregate enforceable outcome for a Zen 7 qualification run or rescored receipt.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QualificationOutcome {
    /// All required quality gates passed and performance measurements are valid.
    Passed,
    /// One or more quality gates failed or required quality measurements were missing.
    Failed,
    /// Quality gates passed, but performance measurements were invalidated by host contention
    /// (or lacked host contention telemetry).
    InvalidMeasurement,
}

impl std::fmt::Display for QualificationOutcome {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Passed => write!(f, "Passed"),
            Self::Failed => write!(f, "Failed"),
            Self::InvalidMeasurement => write!(f, "InvalidMeasurement"),
        }
    }
}

/// Threshold policy used to compute an enforceable [`QualificationDecision`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QualificationThresholds {
    /// Required minimum Zen 7 identity suite accuracy (default `Some(1.0)` in mini mode).
    pub min_identity_acc: Option<f64>,
    /// Required minimum deterministic tool-calling accuracy (default `Some(1.0)` in mini mode).
    pub min_tool_calling_acc: Option<f64>,
    /// Required minimum strict raw-JSON structured output accuracy (default `Some(1.0)` in mini mode).
    pub min_structured_output_acc: Option<f64>,
    /// Require `programmable_memory.passed == true` with exact `0.0` unauthorized and rollback diffs.
    pub require_programmable_memory: bool,
    /// Require native loop-in-middle activity verification (`loop_verified_active == true`).
    pub require_loop_active: bool,
    /// Optional minimum deterministic reasoning accuracy (`--min-reasoning-acc`).
    pub min_reasoning_acc: Option<f64>,
    /// Optional minimum external controls overall accuracy (`--min-controls-acc`).
    pub min_controls_acc: Option<f64>,
    /// Optional minimum PR #247 neutrality/factuality gate accuracy (`--min-gate-acc`).
    pub min_gate_acc: Option<f64>,
    /// Whether `--require-quiet-host` was requested on the CLI.
    pub require_quiet_host: bool,
}

impl QualificationThresholds {
    /// Standard fail-closed thresholds for `mini` qualification mode.
    pub fn mini_defaults(
        min_reasoning_acc: Option<f64>,
        min_controls_acc: Option<f64>,
        min_gate_acc: Option<f64>,
        require_quiet_host: bool,
    ) -> Self {
        Self {
            min_identity_acc: Some(1.0),
            min_tool_calling_acc: Some(1.0),
            min_structured_output_acc: Some(1.0),
            require_programmable_memory: true,
            require_loop_active: false,
            min_reasoning_acc,
            min_controls_acc,
            min_gate_acc,
            require_quiet_host,
        }
    }

    /// Standard fail-closed thresholds for `loop-equal-compute` qualification mode.
    pub fn loop_equal_compute_defaults(
        min_reasoning_acc: Option<f64>,
        min_controls_acc: Option<f64>,
        min_gate_acc: Option<f64>,
        require_quiet_host: bool,
    ) -> Self {
        Self {
            min_identity_acc: None,
            min_tool_calling_acc: None,
            min_structured_output_acc: None,
            require_programmable_memory: false,
            require_loop_active: true,
            min_reasoning_acc,
            min_controls_acc,
            min_gate_acc,
            require_quiet_host,
        }
    }
}

/// Programmable-memory compatibility measurements evaluated by [`evaluate_qualification_decision`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProgrammableMemoryGateInput {
    pub passed: bool,
    pub unauthorized_scope_vs_base_max_logit_diff: f32,
    pub rollback_vs_base_max_logit_diff: f32,
}

/// Normalized measurements fed into [`evaluate_qualification_decision`].
#[derive(Debug, Clone, PartialEq)]
pub struct QualificationInputs {
    pub identity: Option<(usize, usize)>,
    pub tool_calling: Option<(usize, usize)>,
    /// Strict raw-JSON structured output `(passed, total)`.
    pub structured_output: Option<(usize, usize)>,
    /// Whether strict raw-JSON metadata was present (false if legacy receipt omitted `raw_strict_json`).
    pub structured_output_strict_verified: bool,
    pub programmable_memory: Option<ProgrammableMemoryGateInput>,
    pub loop_verified_active: Option<bool>,
    pub reasoning: Option<(usize, usize)>,
    pub controls: Option<(usize, usize)>,
    pub gate: Option<(usize, usize)>,
    pub performance_status: PerformanceMeasurementStatus,
}

/// Explicit, enforceable aggregate qualification verdict embedded into receipts and comparator output.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QualificationDecision {
    pub outcome: QualificationOutcome,
    pub quality_passed: bool,
    pub performance_valid: bool,
    pub reasons: Vec<String>,
    #[serde(default)]
    pub missing_measurements: Vec<String>,
    pub thresholds: QualificationThresholds,
}

#[allow(clippy::cast_precision_loss)]
#[inline]
fn usize_to_f64(v: usize) -> f64 {
    v as f64
}

/// Compute the exact 95% Wilson score confidence interval for `k` successes out of `n` trials
/// at `z = 1.959963984540054`.
///
/// For `n == 0`, returns `mean = 0.0`, `lower = 0.0`, `upper = 1.0`, `half_width = 0.5`.
pub fn wilson_ci_95(k: usize, n: usize) -> ConfidenceInterval {
    if n == 0 {
        return ConfidenceInterval {
            mean: 0.0,
            lower: 0.0,
            upper: 1.0,
            half_width: 0.5,
        };
    }
    let k = k.min(n);
    let nf = usize_to_f64(n);
    let p = usize_to_f64(k) / nf;
    let z2 = Z_95 * Z_95;
    let denom = 1.0 + z2 / nf;
    let center = (p + z2 / (2.0 * nf)) / denom;
    let rad = (p * (1.0 - p) / nf + z2 / (4.0 * nf * nf)).max(0.0).sqrt();
    let margin = (Z_95 / denom) * rad;
    let lower = (center - margin).clamp(0.0, 1.0);
    let upper = (center + margin).clamp(0.0, 1.0);
    let half_width = 0.5 * (upper - lower);
    ConfidenceInterval {
        mean: p,
        lower,
        upper,
        half_width,
    }
}

/// Natural log of the Gamma function `ln(Gamma(z))` for `z > 0` using the 9-term Lanczos
/// approximation (`g = 7`, accuracy ~15 significant digits).
pub fn ln_gamma(z: f64) -> f64 {
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_93,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if z < 0.5 {
        // Reflection formula: Gamma(z) * Gamma(1 - z) = pi / sin(pi * z)
        return PI.ln() - (PI * z).sin().abs().ln() - ln_gamma(1.0 - z);
    }
    let zm1 = z - 1.0;
    let mut x = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        x += c / (zm1 + usize_to_f64(i));
    }
    let t = zm1 + 7.5;
    0.5 * (2.0 * PI).ln() + (zm1 + 0.5) * t.ln() - t + x.ln()
}

/// Natural log of `n!` (`ln(Gamma(n + 1))`), safe for arbitrary `n` without overflow.
#[inline]
pub fn ln_factorial(n: usize) -> f64 {
    if n <= 1 {
        0.0
    } else {
        ln_gamma(usize_to_f64(n) + 1.0)
    }
}

/// Exact two-sided McNemar binomial p-value on discordant pairs `b` (A-pass/B-fail) and `c`
/// (A-fail/B-pass).
///
/// Uses log-factorial / log-gamma with log-sum-exp accumulation so it never overflows or
/// prematurely underflows even for `b + c = 10_000`+.
pub fn mcnemar_exact_two_sided(b: usize, c: usize) -> f64 {
    let n = b.saturating_add(c);
    if n == 0 {
        return 1.0;
    }
    let k = b.min(c);
    if 2 * k == n {
        return 1.0;
    }
    let ln_n_fact = ln_factorial(n);
    let n_ln2 = usize_to_f64(n) * LN_2;

    // Collect log PMF terms for i = 0..=k and accumulate stably via log-sum-exp.
    let mut log_terms = Vec::with_capacity(k + 1);
    let mut max_log = f64::NEG_INFINITY;
    for i in 0..=k {
        let lp = ln_n_fact - ln_factorial(i) - ln_factorial(n - i) - n_ln2;
        if lp > max_log {
            max_log = lp;
        }
        log_terms.push(lp);
    }
    let sum_exp: f64 = log_terms.iter().map(|&lp| (lp - max_log).exp()).sum();
    let log_one_sided = max_log + sum_exp.ln();
    let p_two_sided = (LN_2 + log_one_sided).exp();
    p_two_sided.clamp(0.0, 1.0)
}

/// Deterministic SplitMix64 PRNG (zero external dependencies).
#[derive(Debug, Clone)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn gen_index(&mut self, bound: usize) -> usize {
        debug_assert!(bound > 0);
        // Fast Lemire unbiased multiply-high reduction on u128.
        let r = u128::from(self.next_u64());
        ((r * (bound as u128)) >> 64) as usize
    }
}

/// Compute a linear-interpolated quantile `q in [0.0, 1.0]` on a non-empty sorted slice.
#[allow(clippy::cast_possible_truncation)]
fn sorted_quantile(sorted: &[f64], q: f64) -> f64 {
    debug_assert!(!sorted.is_empty());
    let n = sorted.len();
    if n == 1 {
        return sorted[0];
    }
    let q = q.clamp(0.0, 1.0);
    let pos = q * usize_to_f64(n - 1);
    let lo = (pos.floor().max(0.0) as usize).min(n - 1);
    let hi = (pos.ceil().max(0.0) as usize).min(n - 1);
    if lo == hi {
        sorted[lo]
    } else {
        let frac = pos - usize_to_f64(lo);
        sorted[lo] * (1.0 - frac) + sorted[hi] * frac
    }
}

/// Deterministic paired bootstrap 95% confidence interval on `acc(A) - acc(B)` together with
/// discordant pair counts (`b = A-pass/B-fail`, `c = A-fail/B-pass`) and exact two-sided McNemar
/// p-value.
///
/// # Panics
/// Panics if `a_pass.len() != b_pass.len()`.
pub fn paired_proportion_diff_ci_95(
    a_pass: &[bool],
    b_pass: &[bool],
    n_boot: usize,
    seed: u64,
) -> PairedProportionDiff {
    assert_eq!(
        a_pass.len(),
        b_pass.len(),
        "paired_proportion_diff_ci_95 requires equal-length slices"
    );
    let n = a_pass.len();
    if n == 0 {
        return PairedProportionDiff {
            n: 0,
            a_passed: 0,
            b_passed: 0,
            a_accuracy: 0.0,
            b_accuracy: 0.0,
            diff: 0.0,
            ci_95: ConfidenceInterval {
                mean: 0.0,
                lower: 0.0,
                upper: 0.0,
                half_width: 0.0,
            },
            both_pass: 0,
            a_only: 0,
            b_only: 0,
            both_fail: 0,
            mcnemar_p_two_sided: 1.0,
            n_boot,
            seed,
            significant_at_05: false,
        };
    }

    let mut both_pass = 0usize;
    let mut a_only = 0usize;
    let mut b_only = 0usize;
    let mut both_fail = 0usize;
    let mut pair_deltas: Vec<i8> = Vec::with_capacity(n);

    for (&a, &b) in a_pass.iter().zip(b_pass.iter()) {
        match (a, b) {
            (true, true) => {
                both_pass += 1;
                pair_deltas.push(0);
            }
            (true, false) => {
                a_only += 1;
                pair_deltas.push(1);
            }
            (false, true) => {
                b_only += 1;
                pair_deltas.push(-1);
            }
            (false, false) => {
                both_fail += 1;
                pair_deltas.push(0);
            }
        }
    }

    let a_passed = both_pass + a_only;
    let b_passed = both_pass + b_only;
    let nf = usize_to_f64(n);
    let a_accuracy = usize_to_f64(a_passed) / nf;
    let b_accuracy = usize_to_f64(b_passed) / nf;
    let diff = a_accuracy - b_accuracy;
    let mcnemar_p = mcnemar_exact_two_sided(a_only, b_only);

    let ci_95 = if n_boot == 0 {
        ConfidenceInterval {
            mean: diff,
            lower: diff,
            upper: diff,
            half_width: 0.0,
        }
    } else {
        let mut rng = SplitMix64::new(seed);
        let mut boot_diffs = Vec::with_capacity(n_boot);
        for _ in 0..n_boot {
            let mut acc_delta: i64 = 0;
            for _ in 0..n {
                let idx = rng.gen_index(n);
                acc_delta += i64::from(pair_deltas[idx]);
            }
            #[allow(clippy::cast_precision_loss)]
            boot_diffs.push((acc_delta as f64) / nf);
        }
        boot_diffs.sort_by(f64::total_cmp);
        let lower = sorted_quantile(&boot_diffs, 0.025).clamp(-1.0, 1.0);
        let upper = sorted_quantile(&boot_diffs, 0.975).clamp(-1.0, 1.0);
        ConfidenceInterval {
            mean: diff,
            lower,
            upper,
            half_width: 0.5 * (upper - lower),
        }
    };

    PairedProportionDiff {
        n,
        a_passed,
        b_passed,
        a_accuracy,
        b_accuracy,
        diff,
        ci_95,
        both_pass,
        a_only,
        b_only,
        both_fail,
        mcnemar_p_two_sided: mcnemar_p,
        n_boot,
        seed,
        significant_at_05: mcnemar_p < 0.05,
    }
}

/// Two-sided 95% Student's t critical value `t_{0.975, df}`.
/// Uses exact tabulated values for `df = 1..=30` and Cornish-Fisher expansion for `df > 30`.
pub fn t_critical_95(df: usize) -> f64 {
    const TABLE_1_TO_30: [f64; 30] = [
        12.706_204_736_432_095, // df=1
        4.302_652_729_911_275,  // df=2
        3.182_446_305_284_263,  // df=3
        2.776_445_105_197_798_7, // df=4
        2.570_581_836_614_739_5, // df=5
        2.446_911_848_791_680_6, // df=6
        2.364_624_251_010_299_3, // df=7
        2.306_004_135_033_370_4, // df=8
        2.262_157_162_740_991_5, // df=9
        2.228_138_851_964_938_5, // df=10
        2.200_985_160_082_949,  // df=11
        2.178_812_829_663_417_7, // df=12
        2.160_368_656_461_012_7, // df=13
        2.144_786_687_916_927_3, // df=14
        2.131_449_545_559_323,  // df=15
        2.119_905_299_221_011_2, // df=16
        2.109_815_577_833_180_6, // df=17
        2.100_922_040_240_96,   // df=18
        2.093_024_054_408_263,  // df=19
        2.085_963_447_265_836_4, // df=20
        2.079_613_844_727_662,  // df=21
        2.073_873_067_904_014_7, // df=22
        2.068_657_610_419_040_6, // df=23
        2.063_898_561_628_020_5, // df=24
        2.059_538_552_753_294,  // df=25
        2.055_529_438_642_871,  // df=26
        2.051_830_516_480_283_3, // df=27
        2.048_407_141_795_244,  // df=28
        2.045_229_642_132_703,  // df=29
        2.042_272_456_301_237_3, // df=30
    ];
    if df == 0 {
        return Z_95;
    }
    if df <= TABLE_1_TO_30.len() {
        return TABLE_1_TO_30[df - 1];
    }
    let v = usize_to_f64(df);
    let z = Z_95;
    let z2 = z * z;
    let z3 = z2 * z;
    let z5 = z3 * z2;
    let z7 = z5 * z2;
    z + (z3 + z) / (4.0 * v)
        + (5.0 * z5 + 16.0 * z3 + 3.0 * z) / (96.0 * v * v)
        + (3.0 * z7 + 19.0 * z5 + 17.0 * z3 - 15.0 * z) / (384.0 * v * v * v)
}

/// Continued fraction helper for the regularized incomplete beta function (modified Lentz method).
fn betacf(a: f64, b: f64, x: f64) -> f64 {
    const MAX_ITER: usize = 200;
    const EPS: f64 = 3.0e-14;
    const FPMIN: f64 = 1.0e-300;

    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < FPMIN {
        d = FPMIN;
    }
    d = 1.0 / d;
    let mut h = d;
    for m in 1..=MAX_ITER {
        let mf = usize_to_f64(m);
        let m2 = 2.0 * mf;
        let aa = mf * (b - mf) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        h *= d * c;

        let aa = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < EPS {
            break;
        }
    }
    h
}

/// Regularized incomplete beta function `I_x(a, b)` for `0 <= x <= 1`, `a > 0`, `b > 0`.
fn regularized_incomplete_beta(x: f64, a: f64, b: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let ln_bt = ln_gamma(a + b) - ln_gamma(a) - ln_gamma(b) + a * x.ln() + b * (1.0 - x).ln();
    let bt = ln_bt.exp();
    if x < (a + 1.0) / (a + b + 2.0) {
        (bt * betacf(a, b, x) / a).clamp(0.0, 1.0)
    } else {
        (1.0 - bt * betacf(b, a, 1.0 - x) / b).clamp(0.0, 1.0)
    }
}

/// Exact two-sided Student's t p-value for statistic `t` with `df >= 1` degrees of freedom.
pub fn student_t_p_two_sided(t: f64, df: usize) -> f64 {
    if df == 0 || !t.is_finite() {
        return if t.is_infinite() { 0.0 } else { 1.0 };
    }
    let v = usize_to_f64(df);
    let x = v / (v + t * t);
    regularized_incomplete_beta(x, 0.5 * v, 0.5).clamp(0.0, 1.0)
}

/// Paired Student's t-test and 95% confidence interval on paired NLL deltas (`a_i - b_i`).
///
/// # Panics
/// Panics if `a_nll.len() != b_nll.len()`.
pub fn paired_nll_t_test(a_nll: &[f64], b_nll: &[f64]) -> PairedNllTTest {
    assert_eq!(
        a_nll.len(),
        b_nll.len(),
        "paired_nll_t_test requires equal-length slices"
    );
    let n = a_nll.len();
    if n == 0 {
        return PairedNllTTest {
            n: 0,
            df: 0,
            a_mean: 0.0,
            b_mean: 0.0,
            mean_diff: 0.0,
            std_diff: 0.0,
            std_err: 0.0,
            t_stat: 0.0,
            t_crit_95: Z_95,
            p_value_two_sided: 1.0,
            ci_95: ConfidenceInterval {
                mean: 0.0,
                lower: 0.0,
                upper: 0.0,
                half_width: 0.0,
            },
            significant_at_05: false,
        };
    }

    let nf = usize_to_f64(n);
    let a_mean = a_nll.iter().sum::<f64>() / nf;
    let b_mean = b_nll.iter().sum::<f64>() / nf;
    let diffs: Vec<f64> = a_nll.iter().zip(b_nll.iter()).map(|(a, b)| a - b).collect();
    let mean_diff = diffs.iter().sum::<f64>() / nf;

    if n == 1 {
        return PairedNllTTest {
            n: 1,
            df: 0,
            a_mean,
            b_mean,
            mean_diff,
            std_diff: 0.0,
            std_err: 0.0,
            t_stat: 0.0,
            t_crit_95: Z_95,
            p_value_two_sided: 1.0,
            ci_95: ConfidenceInterval {
                mean: mean_diff,
                lower: mean_diff,
                upper: mean_diff,
                half_width: 0.0,
            },
            significant_at_05: false,
        };
    }

    let df = n - 1;
    let var = diffs
        .iter()
        .map(|&d| {
            let delta = d - mean_diff;
            delta * delta
        })
        .sum::<f64>()
        / usize_to_f64(df);
    let std_diff = var.max(0.0).sqrt();
    let std_err = std_diff / nf.sqrt();
    let t_crit = t_critical_95(df);

    let (t_stat, p_val) = if std_err <= 1e-15 {
        if mean_diff.abs() <= 1e-15 {
            (0.0, 1.0)
        } else {
            // Finite JSON-safe sentinel when variance is identically zero with nonzero shift.
            (mean_diff.signum() * 1.0e6, 0.0)
        }
    } else {
        let t = mean_diff / std_err;
        (t, student_t_p_two_sided(t, df))
    };

    let half_width = t_crit * std_err;
    let ci_95 = ConfidenceInterval {
        mean: mean_diff,
        lower: mean_diff - half_width,
        upper: mean_diff + half_width,
        half_width,
    };

    PairedNllTTest {
        n,
        df,
        a_mean,
        b_mean,
        mean_diff,
        std_diff,
        std_err,
        t_stat,
        t_crit_95: t_crit,
        p_value_two_sided: p_val,
        ci_95,
        significant_at_05: p_val < 0.05,
    }
}

impl LatencyDistribution {
    /// Summarize multi-replicate latency samples (in milliseconds).
    ///
    /// Computes exact median (`p50_ms`), interquartile range (`iqr_ms = p75 - p25`), `p95_ms`,
    /// arithmetic mean, sample standard deviation, coefficient of variation (`cv_pct`), and
    /// 20% symmetric trimmed mean (at least 1 min & 1 max dropped when `len >= 3`, e.g. middle 3
    /// of `R = 5` replicates) to expose host-contention spikes.
    pub fn from_samples(samples_ms: Vec<f64>) -> Self {
        let finite: Vec<f64> = samples_ms.iter().copied().filter(|v| v.is_finite()).collect();
        if finite.is_empty() {
            return Self {
                samples_ms,
                median_ms: 0.0,
                iqr_ms: 0.0,
                p50_ms: 0.0,
                p95_ms: 0.0,
                mean_ms: 0.0,
                std_ms: 0.0,
                cv_pct: 0.0,
                trimmed_mean_ms: 0.0,
            };
        }

        let mut sorted = finite;
        sorted.sort_by(f64::total_cmp);
        let n = sorted.len();
        let nf = usize_to_f64(n);

        let p25 = sorted_quantile(&sorted, 0.25);
        let p50 = sorted_quantile(&sorted, 0.50);
        let p75 = sorted_quantile(&sorted, 0.75);
        let p95 = sorted_quantile(&sorted, 0.95);
        let iqr_ms = (p75 - p25).max(0.0);

        let mean_ms = sorted.iter().sum::<f64>() / nf;
        let std_ms = if n >= 2 {
            let var = sorted
                .iter()
                .map(|&v| {
                    let d = v - mean_ms;
                    d * d
                })
                .sum::<f64>()
                / usize_to_f64(n - 1);
            var.max(0.0).sqrt()
        } else {
            0.0
        };
        let cv_pct = if mean_ms.abs() > 1e-12 {
            (std_ms / mean_ms.abs()) * 100.0
        } else {
            0.0
        };

        let trimmed_mean_ms = if n < 3 {
            mean_ms
        } else {
            #[allow(clippy::cast_possible_truncation)]
            let trim = ((nf * 0.20).floor() as usize).max(1).min((n - 1) / 2);
            let slice = &sorted[trim..n - trim];
            slice.iter().sum::<f64>() / usize_to_f64(slice.len())
        };

        Self {
            samples_ms,
            median_ms: p50,
            iqr_ms,
            p50_ms: p50,
            p95_ms: p95,
            mean_ms,
            std_ms,
            cv_pct,
            trimmed_mean_ms,
        }
    }
}

fn parse_meminfo_kib(content: &str, key: &str) -> Option<f64> {
    for line in content.lines() {
        if let Some(rest) = line.strip_prefix(key) {
            let kib = rest.split_whitespace().next()?.parse::<f64>().ok()?;
            return Some(kib);
        }
    }
    None
}

fn parse_loadavg(content: &str) -> (Option<f64>, Option<f64>, Option<f64>) {
    let mut parts = content.split_whitespace();
    let l1 = parts.next().and_then(|s| s.parse::<f64>().ok());
    let l5 = parts.next().and_then(|s| s.parse::<f64>().ok());
    let l15 = parts.next().and_then(|s| s.parse::<f64>().ok());
    (l1, l5, l15)
}

impl HostContentionSnapshot {
    /// Capture current host contention telemetry from Linux `/proc/loadavg`, `/proc/meminfo`,
    /// and `std::thread::available_parallelism()`.
    ///
    /// Flags `contention_detected = true` whenever `load1 > 0.75 * cores` or
    /// `mem_available_gib < 24.0`.
    pub fn capture() -> Self {
        Self::capture_with_thresholds(None, DEFAULT_MIN_MEM_AVAILABLE_GIB)
    }

    /// Capture current host contention telemetry with an optional custom `max_loadavg` threshold
    /// (defaults to `0.75 * cpu_cores`) and minimum available RAM threshold in GiB.
    pub fn capture_with_thresholds(
        max_loadavg_override: Option<f64>,
        min_mem_available_gib: f64,
    ) -> Self {
        let cpu_cores = std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1);
        let loadavg_text = std::fs::read_to_string("/proc/loadavg").unwrap_or_default();
        let meminfo_text = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
        Self::from_proc_text(
            &loadavg_text,
            &meminfo_text,
            cpu_cores,
            max_loadavg_override,
            min_mem_available_gib,
        )
    }

    /// Construct a [`HostContentionSnapshot`] from raw `/proc/loadavg` and `/proc/meminfo` text.
    /// Useful for deterministic unit testing without touching the host OS.
    pub fn from_proc_text(
        loadavg_text: &str,
        meminfo_text: &str,
        cpu_cores: usize,
        max_loadavg_override: Option<f64>,
        min_mem_available_gib: f64,
    ) -> Self {
        const KIB_PER_GIB: f64 = 1024.0 * 1024.0;
        let cores = cpu_cores.max(1);
        let (load1, load5, load15) = parse_loadavg(loadavg_text);
        let load1_per_core = load1.map(|l| l / usize_to_f64(cores));

        let mem_total_gib = parse_meminfo_kib(meminfo_text, "MemTotal:").map(|k| k / KIB_PER_GIB);
        let mem_available_gib =
            parse_meminfo_kib(meminfo_text, "MemAvailable:").map(|k| k / KIB_PER_GIB);
        let swap_total_kib = parse_meminfo_kib(meminfo_text, "SwapTotal:");
        let swap_free_kib = parse_meminfo_kib(meminfo_text, "SwapFree:");
        let swap_total_gib = swap_total_kib.map(|k| k / KIB_PER_GIB);
        let swap_used_gib = match (swap_total_kib, swap_free_kib) {
            (Some(tot), Some(free)) => Some((tot - free).max(0.0) / KIB_PER_GIB),
            _ => None,
        };

        let max_loadavg_threshold =
            max_loadavg_override.unwrap_or_else(|| DEFAULT_MAX_LOAD_PER_CORE * usize_to_f64(cores));

        let mut warnings = Vec::new();
        let mut contention_detected = false;

        if let Some(l1) = load1 {
            if l1 > max_loadavg_threshold {
                contention_detected = true;
                warnings.push(format!(
                    "High host CPU loadavg: load1={l1:.2} > threshold {max_loadavg_threshold:.2} ({cores} cores; load5={}, load15={})",
                    load5.map_or_else(|| "n/a".to_string(), |v| format!("{v:.2}")),
                    load15.map_or_else(|| "n/a".to_string(), |v| format!("{v:.2}")),
                ));
            }
        }
        if let Some(avail) = mem_available_gib {
            if avail < min_mem_available_gib {
                contention_detected = true;
                warnings.push(format!(
                    "Low available host RAM: {avail:.2} GiB < {min_mem_available_gib:.2} GiB threshold (swap_used={} GiB)",
                    swap_used_gib.map_or_else(|| "n/a".to_string(), |v| format!("{v:.2}")),
                ));
            }
        }

        Self {
            timestamp_utc: chrono::Utc::now().to_rfc3339(),
            cpu_cores: cores,
            load1,
            load5,
            load15,
            load1_per_core,
            mem_total_gib,
            mem_available_gib,
            swap_total_gib,
            swap_used_gib,
            max_loadavg_threshold,
            min_mem_available_gib_threshold: min_mem_available_gib,
            contention_detected,
            warnings,
        }
    }
}

impl StageContentionRecord {
    /// Pair a pre-stage and post-stage [`HostContentionSnapshot`] into a stage record.
    pub fn new(
        stage: impl Into<String>,
        before: HostContentionSnapshot,
        after: HostContentionSnapshot,
    ) -> Self {
        let stage = stage.into();
        let contention_detected = before.contention_detected || after.contention_detected;
        let mut warnings = Vec::new();
        for w in &before.warnings {
            warnings.push(format!("[{stage}:before] {w}"));
        }
        for w in &after.warnings {
            warnings.push(format!("[{stage}:after] {w}"));
        }
        Self {
            stage,
            before,
            after,
            contention_detected,
            warnings,
        }
    }
}

impl HostContentionSummary {
    /// Standard explanation of which metrics remain strictly valid under host contention.
    pub const INVARIANCE_NOTE: &'static str = "Deterministic greedy accuracy (fixed token budget), held-out NLL/perplexity, and exact layer-token matched equal-compute budgets (e.g., 180/128/100) are contention-invariant; wall_clock_matched accuracy and raw latency measurements are tainted when host contention is detected.";

    /// Derive the structured [`PerformanceMeasurementStatus`] from all stage `before` and `after`
    /// snapshots (also compatible with legacy v3 receipts that omitted `performance_status`).
    pub fn evaluate_performance_status(&self) -> PerformanceMeasurementStatus {
        let mut reasons = Vec::new();
        for s in &self.stages {
            if s.before.contention_detected {
                if s.before.warnings.is_empty() {
                    reasons.push(format!("[{}:before] host contention detected", s.stage));
                } else {
                    for w in &s.before.warnings {
                        reasons.push(format!("[{}:before] {w}", s.stage));
                    }
                }
            }
            if s.after.contention_detected {
                if s.after.warnings.is_empty() {
                    reasons.push(format!("[{}:after] host contention detected", s.stage));
                } else {
                    for w in &s.after.warnings {
                        reasons.push(format!("[{}:after] {w}", s.stage));
                    }
                }
            }
            if s.contention_detected
                && !s.before.contention_detected
                && !s.after.contention_detected
            {
                if s.warnings.is_empty() {
                    reasons.push(format!("[{}] host contention detected", s.stage));
                } else {
                    reasons.extend(s.warnings.iter().cloned());
                }
            }
        }
        if !reasons.is_empty() {
            return PerformanceMeasurementStatus::InvalidMeasurement { reasons };
        }
        if self.any_contention_detected {
            let fallback = if self.warnings.is_empty() {
                vec!["host contention detected during run".to_string()]
            } else {
                self.warnings.clone()
            };
            return PerformanceMeasurementStatus::InvalidMeasurement { reasons: fallback };
        }
        if self.stages.is_empty() {
            return PerformanceMeasurementStatus::Unmonitored;
        }
        PerformanceMeasurementStatus::Valid
    }

    /// Aggregate a sequence of per-stage contention records into a run-level summary.
    ///
    /// If ANY stage recorded `contention_detected == true` (in `before`, `after`, or stage flag),
    /// `performance_status` is set to [`PerformanceMeasurementStatus::InvalidMeasurement`],
    /// blocking any latency/throughput claim while preserving deterministic greedy diagnostics.
    pub fn from_stages(stages: Vec<StageContentionRecord>) -> Self {
        let any_contention_detected = stages.iter().any(|s| {
            s.contention_detected || s.before.contention_detected || s.after.contention_detected
        });
        let mut peak_load1: Option<f64> = None;
        let mut min_mem_available_gib: Option<f64> = None;
        let mut warnings = Vec::new();

        for s in &stages {
            for snap in [&s.before, &s.after] {
                if let Some(l1) = snap.load1 {
                    peak_load1 = Some(peak_load1.map_or(l1, |cur| cur.max(l1)));
                }
                if let Some(mem) = snap.mem_available_gib {
                    min_mem_available_gib =
                        Some(min_mem_available_gib.map_or(mem, |cur| cur.min(mem)));
                }
            }
            warnings.extend(s.warnings.iter().cloned());
        }

        let mut summary = Self {
            any_contention_detected,
            wall_clock_matched_tainted: any_contention_detected,
            performance_status: PerformanceMeasurementStatus::Unmonitored,
            peak_load1,
            min_mem_available_gib,
            contention_invariance_note: Self::INVARIANCE_NOTE.to_string(),
            warnings,
            stages,
        };
        summary.performance_status = summary.evaluate_performance_status();
        summary
    }
}

fn accuracy_meets_threshold(passed: usize, total: usize, min_acc: f64) -> bool {
    if total == 0 || !min_acc.is_finite() {
        return false;
    }
    if min_acc >= 1.0 {
        return passed == total;
    }
    (usize_to_f64(passed) / usize_to_f64(total)) + 1e-12 >= min_acc
}

/// Compute an explicit, fail-closed [`QualificationDecision`] from normalized suite metrics,
/// programmable-memory checks, optional threshold policies, and host contention telemetry.
pub fn evaluate_qualification_decision(
    inputs: &QualificationInputs,
    thresholds: QualificationThresholds,
) -> QualificationDecision {
    let mut quality_passed = true;
    let mut reasons = Vec::new();
    let mut missing_measurements = Vec::new();

    // 1. Identity suite
    match (inputs.identity, thresholds.min_identity_acc) {
        (Some((passed, total)), Some(min_acc)) => {
            if !accuracy_meets_threshold(passed, total, min_acc) {
                quality_passed = false;
                let acc = if total > 0 {
                    usize_to_f64(passed) / usize_to_f64(total)
                } else {
                    0.0
                };
                reasons.push(format!(
                    "identity failed: {passed}/{total} ({:.1}%) < required {:.1}%",
                    acc * 100.0,
                    min_acc * 100.0
                ));
            }
        }
        (None, Some(_)) => {
            quality_passed = false;
            missing_measurements.push("identity".to_string());
            reasons.push("identity missing (required by qualification policy)".to_string());
        }
        (None, None) => {
            missing_measurements.push("identity".to_string());
        }
        (Some(_), None) => {}
    }

    // 2. Tool calling suite
    match (inputs.tool_calling, thresholds.min_tool_calling_acc) {
        (Some((passed, total)), Some(min_acc)) => {
            if !accuracy_meets_threshold(passed, total, min_acc) {
                quality_passed = false;
                let acc = if total > 0 {
                    usize_to_f64(passed) / usize_to_f64(total)
                } else {
                    0.0
                };
                reasons.push(format!(
                    "tool_calling failed: {passed}/{total} ({:.1}%) < required {:.1}%",
                    acc * 100.0,
                    min_acc * 100.0
                ));
            }
        }
        (None, Some(_)) => {
            quality_passed = false;
            missing_measurements.push("tool_calling".to_string());
            reasons.push("tool_calling missing (required by qualification policy)".to_string());
        }
        (None, None) => {
            missing_measurements.push("tool_calling".to_string());
        }
        (Some(_), None) => {}
    }

    // 3. Structured output suite (strict raw JSON)
    match (
        inputs.structured_output,
        thresholds.min_structured_output_acc,
    ) {
        (Some((passed, total)), Some(min_acc)) => {
            if !inputs.structured_output_strict_verified {
                quality_passed = false;
                missing_measurements.push("structured_output.raw_strict_json".to_string());
                reasons.push(
                    "structured_output missing raw_strict_json telemetry (cannot verify strict raw JSON)".to_string(),
                );
            } else if !accuracy_meets_threshold(passed, total, min_acc) {
                quality_passed = false;
                let acc = if total > 0 {
                    usize_to_f64(passed) / usize_to_f64(total)
                } else {
                    0.0
                };
                reasons.push(format!(
                    "structured_output (strict raw JSON) failed: {passed}/{total} ({:.1}%) < required {:.1}%",
                    acc * 100.0,
                    min_acc * 100.0
                ));
            }
        }
        (None, Some(_)) => {
            quality_passed = false;
            missing_measurements.push("structured_output".to_string());
            reasons.push("structured_output missing (required by qualification policy)".to_string());
        }
        (None, None) => {
            missing_measurements.push("structured_output".to_string());
        }
        (Some(_), None) => {}
    }

    // 4. Programmable memory compatibility
    match (
        inputs.programmable_memory,
        thresholds.require_programmable_memory,
    ) {
        (Some(pm), true) => {
            if !pm.passed {
                quality_passed = false;
                reasons.push("programmable_memory.passed is false".to_string());
            }
            if !pm.unauthorized_scope_vs_base_max_logit_diff.is_finite()
                || pm.unauthorized_scope_vs_base_max_logit_diff != 0.0
            {
                quality_passed = false;
                reasons.push(format!(
                    "programmable_memory unauthorized_scope_vs_base_max_logit_diff = {} != 0.0",
                    pm.unauthorized_scope_vs_base_max_logit_diff
                ));
            }
            if !pm.rollback_vs_base_max_logit_diff.is_finite()
                || pm.rollback_vs_base_max_logit_diff != 0.0
            {
                quality_passed = false;
                reasons.push(format!(
                    "programmable_memory rollback_vs_base_max_logit_diff = {} != 0.0",
                    pm.rollback_vs_base_max_logit_diff
                ));
            }
        }
        (None, true) => {
            quality_passed = false;
            missing_measurements.push("programmable_memory".to_string());
            reasons
                .push("programmable_memory missing (required by qualification policy)".to_string());
        }
        (None, false) => {
            missing_measurements.push("programmable_memory".to_string());
        }
        (Some(_), false) => {}
    }

    // 5. Native loop-in-middle activity verification (loop-equal-compute mode)
    if thresholds.require_loop_active {
        match inputs.loop_verified_active {
            Some(true) => {}
            Some(false) => {
                quality_passed = false;
                reasons.push("loop_verified_active is false".to_string());
            }
            None => {
                quality_passed = false;
                missing_measurements.push("loop_verified_active".to_string());
                reasons.push("loop_verified_active missing".to_string());
            }
        }
    }

    // 6. Optional minimum deterministic reasoning accuracy (--min-reasoning-acc)
    if let Some(min_acc) = thresholds.min_reasoning_acc {
        match inputs.reasoning {
            Some((passed, total)) => {
                if !accuracy_meets_threshold(passed, total, min_acc) {
                    quality_passed = false;
                    let acc = if total > 0 {
                        usize_to_f64(passed) / usize_to_f64(total)
                    } else {
                        0.0
                    };
                    reasons.push(format!(
                        "reasoning failed: {passed}/{total} ({:.1}%) < --min-reasoning-acc {:.1}%",
                        acc * 100.0,
                        min_acc * 100.0
                    ));
                }
            }
            None => {
                quality_passed = false;
                missing_measurements.push("reasoning".to_string());
                reasons.push("reasoning missing (required by --min-reasoning-acc)".to_string());
            }
        }
    }

    // 7. Optional minimum external controls accuracy (--min-controls-acc)
    if let Some(min_acc) = thresholds.min_controls_acc {
        match inputs.controls {
            Some((passed, total)) if total > 0 => {
                if !accuracy_meets_threshold(passed, total, min_acc) {
                    quality_passed = false;
                    let acc = usize_to_f64(passed) / usize_to_f64(total);
                    reasons.push(format!(
                        "controls failed: {passed}/{total} ({:.1}%) < --min-controls-acc {:.1}%",
                        acc * 100.0,
                        min_acc * 100.0
                    ));
                }
            }
            _ => {
                quality_passed = false;
                missing_measurements.push("controls".to_string());
                reasons.push("controls missing (required by --min-controls-acc)".to_string());
            }
        }
    } else if inputs.controls.is_none() {
        missing_measurements.push("controls".to_string());
    }

    // 8. Optional minimum PR #247 neutrality/factuality gate accuracy (--min-gate-acc)
    if let Some(min_acc) = thresholds.min_gate_acc {
        match inputs.gate {
            Some((passed, total)) if total > 0 => {
                if !accuracy_meets_threshold(passed, total, min_acc) {
                    quality_passed = false;
                    let acc = usize_to_f64(passed) / usize_to_f64(total);
                    reasons.push(format!(
                        "controls.gate failed: {passed}/{total} ({:.1}%) < --min-gate-acc {:.1}%",
                        acc * 100.0,
                        min_acc * 100.0
                    ));
                }
            }
            _ => {
                quality_passed = false;
                missing_measurements.push("controls.gate".to_string());
                reasons.push("controls.gate missing (required by --min-gate-acc)".to_string());
            }
        }
    }

    // 9. Performance measurement validity (host contention)
    let performance_valid = match &inputs.performance_status {
        PerformanceMeasurementStatus::Valid => true,
        PerformanceMeasurementStatus::InvalidMeasurement {
            reasons: perf_reasons,
        } => {
            if perf_reasons.is_empty() {
                reasons.push(
                    "performance_status=InvalidMeasurement: host contention detected".to_string(),
                );
            } else {
                for r in perf_reasons {
                    reasons.push(format!("performance_status=InvalidMeasurement: {r}"));
                }
            }
            false
        }
        PerformanceMeasurementStatus::Unmonitored => {
            missing_measurements.push("host_contention".to_string());
            reasons.push(
                "performance_status=Unmonitored: host_contention telemetry missing (cannot certify latency/throughput)".to_string(),
            );
            false
        }
    };

    let outcome = if !quality_passed {
        QualificationOutcome::Failed
    } else if !performance_valid {
        QualificationOutcome::InvalidMeasurement
    } else {
        QualificationOutcome::Passed
    };

    QualificationDecision {
        outcome,
        quality_passed,
        performance_valid,
        reasons,
        missing_measurements,
        thresholds,
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wilson_ci_95_matches_exact_textbook_values() {
        // 0 / 20: lower = 0.0, upper = z^2 / (n + z^2)
        let ci_0 = wilson_ci_95(0, 20);
        let z2 = Z_95 * Z_95;
        let expected_upper_0 = z2 / (20.0 + z2);
        assert_eq!(ci_0.mean, 0.0);
        assert_eq!(ci_0.lower, 0.0);
        assert!((ci_0.upper - expected_upper_0).abs() < 1e-12);
        assert!((ci_0.upper - 0.161_125_156).abs() < 1e-6);
        assert!((ci_0.half_width - 0.5 * expected_upper_0).abs() < 1e-12);

        // 20 / 20: symmetric with 0 / 20
        let ci_20 = wilson_ci_95(20, 20);
        assert_eq!(ci_20.mean, 1.0);
        assert_eq!(ci_20.upper, 1.0);
        assert!((ci_20.lower - (1.0 - expected_upper_0)).abs() < 1e-12);
        assert!((ci_20.lower - 0.838_874_844).abs() < 1e-6);

        // 9 / 20: mean = 0.45, exact Wilson 95% CI = [0.258197858256, 0.657914657550] (~±20.0 pp)
        let ci_9 = wilson_ci_95(9, 20);
        assert!((ci_9.mean - 0.45).abs() < 1e-12);
        assert!((ci_9.lower - 0.258_197_858_256).abs() < 1e-9);
        assert!((ci_9.upper - 0.657_914_657_550).abs() < 1e-9);
        assert!((ci_9.half_width - 0.199_858_399_647).abs() < 1e-9);

        // 95 / 100: mean = 0.95, exact Wilson 95% CI = [0.888249530768, 0.978456320846]
        let ci_95 = wilson_ci_95(95, 100);
        assert!((ci_95.mean - 0.95).abs() < 1e-12);
        assert!((ci_95.lower - 0.888_249_530_768).abs() < 1e-9);
        assert!((ci_95.upper - 0.978_456_320_846).abs() < 1e-9);

        // 0 / 0 edge case
        let ci_empty = wilson_ci_95(0, 0);
        assert_eq!(ci_empty.mean, 0.0);
        assert_eq!(ci_empty.lower, 0.0);
        assert_eq!(ci_empty.upper, 1.0);
        assert_eq!(ci_empty.half_width, 0.5);
    }

    #[test]
    fn mcnemar_exact_two_sided_matches_textbook_and_handles_large_n() {
        // b=10, c=0 -> 2 * 2^-10 = 1/512 = 0.001953125
        let p_10_0 = mcnemar_exact_two_sided(10, 0);
        assert!((p_10_0 - 0.001_953_125).abs() < 1e-12, "got {p_10_0}");
        // Symmetric in (b, c)
        assert!((mcnemar_exact_two_sided(0, 10) - p_10_0).abs() < 1e-12);

        // b=5, c=5 -> 1.0
        assert!((mcnemar_exact_two_sided(5, 5) - 1.0).abs() < 1e-12);

        // b=1, c=0 -> 2 * 0.5 = 1.0
        assert!((mcnemar_exact_two_sided(1, 0) - 1.0).abs() < 1e-12);

        // b=0, c=0 -> 1.0
        assert_eq!(mcnemar_exact_two_sided(0, 0), 1.0);

        // b=6, c=1 -> 2 * (1 + 7) / 128 = 16 / 128 = 0.125
        assert!((mcnemar_exact_two_sided(6, 1) - 0.125).abs() < 1e-12);

        // Large discordant count b+c = 10_000 must never overflow or return NaN
        let p_big_eq = mcnemar_exact_two_sided(5_000, 5_000);
        assert_eq!(p_big_eq, 1.0);

        let p_big_skew = mcnemar_exact_two_sided(5_200, 4_800);
        assert!(p_big_skew.is_finite() && p_big_skew > 0.0 && p_big_skew < 1e-4);
        // Normal approximation for z = (5200 - 5000)/50 = 4.0 gives p ≈ 6.33e-5
        assert!((p_big_skew - 6.45e-5).abs() < 5e-6, "got {p_big_skew}");
    }

    #[test]
    fn paired_proportion_diff_bootstrap_is_deterministic_and_accurate() {
        let a = vec![
            true, true, true, true, true, true, true, true, true, true, true, true, false, false,
            false, false, false, false, false, false,
        ];
        let b = vec![
            true, true, false, false, false, false, false, false, false, false, false, false,
            false, false, false, false, false, false, false, false,
        ];
        let r1 = paired_proportion_diff_ci_95(&a, &b, 5_000, 12345);
        let r2 = paired_proportion_diff_ci_95(&a, &b, 5_000, 12345);
        assert_eq!(r1, r2, "paired bootstrap must be bit-identical for same seed");
        assert_eq!(r1.n, 20);
        assert_eq!(r1.both_pass, 2);
        assert_eq!(r1.a_only, 10);
        assert_eq!(r1.b_only, 0);
        assert_eq!(r1.both_fail, 8);
        assert!((r1.diff - 0.5).abs() < 1e-12);
        assert!((r1.mcnemar_p_two_sided - 0.001_953_125).abs() < 1e-12);
        assert!(r1.significant_at_05);
        assert!(r1.ci_95.lower > 0.20 && r1.ci_95.upper <= 0.75);
        assert!(r1.ci_95.lower <= r1.diff && r1.diff <= r1.ci_95.upper);
    }

    #[test]
    fn paired_nll_t_test_matches_exact_student_t() {
        // 10 passages where A is consistently ~0.20 lower NLL than B
        let b = [1.0, 1.5, 2.0, 1.2, 3.8, 1.4, 1.8, 2.6, 1.3, 1.8];
        let a = [0.82, 1.28, 1.79, 1.01, 3.55, 1.22, 1.61, 2.38, 1.12, 1.60];
        let res = paired_nll_t_test(&a, &b);
        assert_eq!(res.n, 10);
        assert_eq!(res.df, 9);
        assert!(res.mean_diff < -0.18 && res.mean_diff > -0.23);
        assert!(res.std_err > 0.0);
        assert!(res.t_stat < -10.0);
        assert!((res.t_crit_95 - 2.262_157_162_740_991_5).abs() < 1e-12);
        assert!(res.p_value_two_sided < 1e-6);
        assert!(res.significant_at_05);
        assert!(res.ci_95.upper < 0.0);

        // Verify Student's t p-value at exact 95% critical value is 0.05
        let p_crit = student_t_p_two_sided(t_critical_95(9), 9);
        assert!((p_crit - 0.05).abs() < 1e-9, "got {p_crit}");

        // Identical NLL vectors -> diff = 0, p = 1.0
        let eq = paired_nll_t_test(&b, &b);
        assert_eq!(eq.mean_diff, 0.0);
        assert_eq!(eq.p_value_two_sided, 1.0);
        assert!(!eq.significant_at_05);
    }

    #[test]
    fn latency_distribution_computes_median_iqr_cv_and_trimmed_mean() {
        // 4 clean replicates around 35ms plus 1 contention spike at 120ms
        let dist = LatencyDistribution::from_samples(vec![34.0, 35.0, 120.0, 36.0, 35.0]);
        assert_eq!(dist.samples_ms.len(), 5);
        // Sorted: [34, 35, 35, 36, 120]
        assert!((dist.median_ms - 35.0).abs() < 1e-12);
        assert!((dist.p50_ms - 35.0).abs() < 1e-12);
        // p25 = 35.0, p75 = 36.0 -> iqr = 1.0
        assert!((dist.iqr_ms - 1.0).abs() < 1e-12);
        // p95 = sorted[3] + 0.8*(sorted[4] - sorted[3]) = 36 + 0.8*84 = 103.2
        assert!((dist.p95_ms - 103.2).abs() < 1e-9);
        // Mean = 260 / 5 = 52.0
        assert!((dist.mean_ms - 52.0).abs() < 1e-12);
        // Trimmed mean drops 34 and 120 -> mean([35, 35, 36]) = 35.3333...
        assert!((dist.trimmed_mean_ms - (106.0 / 3.0)).abs() < 1e-9);
        assert!(dist.cv_pct > 70.0, "spike should cause high CV%, got {}", dist.cv_pct);
    }

    #[test]
    fn host_contention_snapshot_parses_proc_and_flags_thresholds() {
        let quiet_load = "2.10 1.85 1.70 1/512 98765\n";
        let quiet_mem = "\
MemTotal:       134217728 kB
MemFree:         67108864 kB
MemAvailable:    83886080 kB
SwapTotal:       16777216 kB
SwapFree:        16777216 kB
";
        let quiet = HostContentionSnapshot::from_proc_text(quiet_load, quiet_mem, 20, None, 24.0);
        assert_eq!(quiet.cpu_cores, 20);
        assert!((quiet.load1.unwrap() - 2.10).abs() < 1e-9);
        assert!((quiet.load5.unwrap() - 1.85).abs() < 1e-9);
        assert!((quiet.load15.unwrap() - 1.70).abs() < 1e-9);
        assert!((quiet.mem_available_gib.unwrap() - 80.0).abs() < 1e-9);
        assert!((quiet.swap_used_gib.unwrap() - 0.0).abs() < 1e-9);
        assert!(!quiet.contention_detected);
        assert!(quiet.warnings.is_empty());

        let busy_load = "34.50 28.10 25.00 12/4096 12345\n";
        let low_mem = "\
MemTotal:       134217728 kB
MemFree:          4194304 kB
MemAvailable:    16777216 kB
SwapTotal:      104857600 kB
SwapFree:        73400320 kB
";
        let busy = HostContentionSnapshot::from_proc_text(busy_load, low_mem, 20, None, 24.0);
        assert!(busy.contention_detected);
        assert_eq!(busy.warnings.len(), 2);
        assert!((busy.mem_available_gib.unwrap() - 16.0).abs() < 1e-9);
        assert!((busy.swap_used_gib.unwrap() - 30.0).abs() < 1e-9);

        // Live capture should always succeed and populate cpu_cores >= 1
        let live = HostContentionSnapshot::capture();
        assert!(live.cpu_cores >= 1);
        #[cfg(target_os = "linux")]
        {
            assert!(live.load1.is_some());
            assert!(live.mem_available_gib.is_some());
        }
    }

    fn make_quiet_snap() -> HostContentionSnapshot {
        let quiet_load = "1.50 1.25 1.10 1/256 1234\n";
        let quiet_mem = "\
MemTotal:       134217728 kB
MemFree:         67108864 kB
MemAvailable:    83886080 kB
SwapTotal:       16777216 kB
SwapFree:        16777216 kB
";
        HostContentionSnapshot::from_proc_text(quiet_load, quiet_mem, 20, None, 24.0)
    }

    fn make_busy_snap() -> HostContentionSnapshot {
        let busy_load = "32.00 26.00 20.00 10/1024 5678\n";
        let low_mem = "\
MemTotal:       134217728 kB
MemFree:          4194304 kB
MemAvailable:    16777216 kB
SwapTotal:       16777216 kB
SwapFree:         8388608 kB
";
        HostContentionSnapshot::from_proc_text(busy_load, low_mem, 20, None, 24.0)
    }

    fn clean_mini_inputs(perf: PerformanceMeasurementStatus) -> QualificationInputs {
        QualificationInputs {
            identity: Some((3, 3)),
            tool_calling: Some((3, 3)),
            structured_output: Some((3, 3)),
            structured_output_strict_verified: true,
            programmable_memory: Some(ProgrammableMemoryGateInput {
                passed: true,
                unauthorized_scope_vs_base_max_logit_diff: 0.0,
                rollback_vs_base_max_logit_diff: 0.0,
            }),
            loop_verified_active: None,
            reasoning: Some((16, 20)),
            controls: Some((21, 25)),
            gate: Some((13, 15)),
            performance_status: perf,
        }
    }

    #[test]
    fn mid_run_contention_produces_invalid_measurement_while_preserving_quality_diagnostics() {
        // Stage 1 (startup/model_load): completely clean.
        let s1 = StageContentionRecord::new("model_load", make_quiet_snap(), make_quiet_snap());
        assert!(!s1.contention_detected);

        // Stage 2 (latency_L1): quiet before, busy AFTER (mid-run contention!).
        let s2 = StageContentionRecord::new("latency_L1", make_quiet_snap(), make_busy_snap());
        assert!(s2.contention_detected);

        // Stage 3 (reasoning): clean again after spike subsides.
        let s3 = StageContentionRecord::new("reasoning", make_quiet_snap(), make_quiet_snap());
        assert!(!s3.contention_detected);

        let summary = HostContentionSummary::from_stages(vec![s1, s2, s3]);
        assert!(summary.any_contention_detected);
        assert!(summary.wall_clock_matched_tainted);
        assert!(summary.performance_status.is_invalid());
        assert!(!summary.performance_status.is_valid());
        let reasons = summary.performance_status.reasons();
        assert!(
            reasons.iter().any(|r| r.contains("[latency_L1:after]")),
            "expected [latency_L1:after] reason, got {reasons:?}"
        );

        // Quality gates all pass, yet decision MUST be InvalidMeasurement (blocking perf claims)
        // while preserving quality_passed == true.
        let decision = evaluate_qualification_decision(
            &clean_mini_inputs(summary.performance_status.clone()),
            QualificationThresholds::mini_defaults(Some(0.75), Some(0.80), Some(0.80), true),
        );
        assert_eq!(decision.outcome, QualificationOutcome::InvalidMeasurement);
        assert!(decision.quality_passed);
        assert!(!decision.performance_valid);
        assert!(
            decision
                .reasons
                .iter()
                .any(|r| r.contains("InvalidMeasurement") && r.contains("latency_L1:after")),
            "reasons: {:?}",
            decision.reasons
        );
    }

    #[test]
    fn qualification_decision_fails_closed_on_quality_and_passes_on_clean_run() {
        // Clean quiet run with all gates satisfied -> Passed
        let clean_stage =
            StageContentionRecord::new("latency_L1", make_quiet_snap(), make_quiet_snap());
        let clean_summary = HostContentionSummary::from_stages(vec![clean_stage]);
        assert_eq!(
            clean_summary.performance_status,
            PerformanceMeasurementStatus::Valid
        );
        let pass_dec = evaluate_qualification_decision(
            &clean_mini_inputs(clean_summary.performance_status.clone()),
            QualificationThresholds::mini_defaults(Some(0.80), Some(0.80), Some(0.85), true),
        );
        assert_eq!(pass_dec.outcome, QualificationOutcome::Passed);
        assert!(pass_dec.quality_passed);
        assert!(pass_dec.performance_valid);
        assert!(pass_dec.reasons.is_empty());

        // Strict structured output 2/3 fails closed
        let mut bad_json = clean_mini_inputs(PerformanceMeasurementStatus::Valid);
        bad_json.structured_output = Some((2, 3));
        let dec = evaluate_qualification_decision(
            &bad_json,
            QualificationThresholds::mini_defaults(None, None, None, false),
        );
        assert_eq!(dec.outcome, QualificationOutcome::Failed);
        assert!(!dec.quality_passed);
        assert!(dec.performance_valid);
        assert!(dec
            .reasons
            .iter()
            .any(|r| r.contains("structured_output")));

        // Programmable memory unauthorized leakage != 0.0 fails closed even if passed==true
        let mut bad_mem = clean_mini_inputs(PerformanceMeasurementStatus::Valid);
        bad_mem.programmable_memory = Some(ProgrammableMemoryGateInput {
            passed: true,
            unauthorized_scope_vs_base_max_logit_diff: 1e-4,
            rollback_vs_base_max_logit_diff: 0.0,
        });
        let dec_mem = evaluate_qualification_decision(
            &bad_mem,
            QualificationThresholds::mini_defaults(None, None, None, false),
        );
        assert_eq!(dec_mem.outcome, QualificationOutcome::Failed);
        assert!(!dec_mem.quality_passed);
        assert!(dec_mem
            .reasons
            .iter()
            .any(|r| r.contains("unauthorized_scope_vs_base_max_logit_diff")));

        // Threshold failure (--min-reasoning-acc 0.90 when reasoning is 16/20 = 0.80)
        let dec_reason = evaluate_qualification_decision(
            &clean_mini_inputs(PerformanceMeasurementStatus::Valid),
            QualificationThresholds::mini_defaults(Some(0.90), None, None, false),
        );
        assert_eq!(dec_reason.outcome, QualificationOutcome::Failed);
        assert!(!dec_reason.quality_passed);
        assert!(dec_reason
            .reasons
            .iter()
            .any(|r| r.contains("--min-reasoning-acc")));

        // Missing controls when --min-controls-acc is requested fails closed
        let mut missing_ctrl = clean_mini_inputs(PerformanceMeasurementStatus::Valid);
        missing_ctrl.controls = None;
        let dec_missing = evaluate_qualification_decision(
            &missing_ctrl,
            QualificationThresholds::mini_defaults(None, Some(0.80), None, false),
        );
        assert_eq!(dec_missing.outcome, QualificationOutcome::Failed);
        assert!(dec_missing
            .missing_measurements
            .iter()
            .any(|m| m == "controls"));
    }

    #[test]
    fn build_provenance_reads_compile_time_env_and_flags_runtime_cwd_mismatch() {
        let prov = BuildProvenance::from_compile_env();
        // Compiled inside git checkout via hanzo-engine/build.rs: must bake 40-char hex git SHA,
        // build profile, and hanzo-ml dependency rev without shelling out at runtime.
        assert_eq!(
            prov.git_sha.len(),
            40,
            "expected 40-char baked git SHA, got {:?}",
            prov.git_sha
        );
        assert!(
            prov.git_sha.chars().all(|c| c.is_ascii_hexdigit()),
            "git_sha must be hex: {:?}",
            prov.git_sha
        );
        assert_ne!(prov.build_profile, "unknown");
        assert_ne!(prov.hanzo_ml_dep_rev, "unknown");
        assert!(prov.git_dirty.is_some());

        // Executable identity (std::env::current_exe() + streaming SHA-256)
        assert!(
            prov.executable_path.as_deref().is_some_and(|p| !p.is_empty()),
            "expected executable_path from current_exe()"
        );
        let exe_sha = prov
            .executable_sha256
            .as_deref()
            .expect("expected executable_sha256 from current_exe()");
        assert_eq!(exe_sha.len(), 64, "expected 64-char SHA-256 hex, got {exe_sha}");
        assert!(exe_sha.chars().all(|c| c.is_ascii_hexdigit()));
        let (_, direct_sha) = current_exe_identity();
        assert_eq!(direct_sha.as_deref(), Some(exe_sha));

        // Matching CWD SHA -> no mismatch
        let (mismatch_same, warn_same) = prov.check_runtime_cwd_sha(Some(&prov.git_sha));
        assert!(!mismatch_same);
        assert!(warn_same.is_none());

        // Different CWD SHA -> mismatch flagged with diagnostic warning
        let fake_sha = "0000000000000000000000000000000000000000";
        let (mismatch_diff, warn_diff) = prov.check_runtime_cwd_sha(Some(fake_sha));
        assert!(mismatch_diff);
        assert!(warn_diff.as_deref().unwrap_or("").contains(fake_sha));
    }
}

