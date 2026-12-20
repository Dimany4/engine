//! Unified P1 Qualification Harness for Zen 7 Mini (Compressed GGUF vs Reference) and
//! Native Loop-in-Middle Equal-Compute Evaluation.
//!
//! Supports two modes via `--mode`:
//!
//! - `--mode mini`:
//!   Evaluates a Zen 7 GGUF checkpoint (`Q4_K_M`, `MIXED-v2`, `PQ2_0`, `PTQ1_0`, etc., with
//!   optional companion `--ple`, optional `--delta-bundle`, and optional `--num-loops` /
//!   `--loop-weights`) on:
//!   1. **Latency & residency**: TTFT (time to first token in ms, separate from decode `ms/tok`),
//!      prefill throughput, single-token decode latency (`ms/tok` and `tok/s`), GGUF disk &
//!      tensor byte footprint (per-dtype breakdown), process peak RSS (`VmHWM`), and commit SHA
//!      + streaming model SHA-256 provenance.
//!   2. **External controls & PR #247 gate**: neutrality/factuality gate prompts via
//!      `--controls-json` (supports both `{ "controls": [...] }` and bare `[...]` `ControlCase`
//!      schemas; zero private corpora hardcoded).
//!   3. **Held-out perplexity / mean NLL**: 10-passage deterministic public reference suite
//!      (math, code, science, systems, reasoning).
//!   4. **Deterministic multi-step reasoning**: 20-task suite (GSM word problems, arithmetic /
//!      number theory, combinatorics / logic, Python code traces) with exact numeric/regex
//!      verification.
//!   5. **Zen 7 identity**: 3 deterministic identity & anti-hallucination probes.
//!   6. **Tool calling**: 3 deterministic tool-invocation prompts verifying valid JSON, exact
//!      tool selection, and typed arguments.
//!   7. **Structured output**: 3 deterministic strict-JSON schema compliance prompts verifying
//!      exact schema keys, nested objects/arrays, types, and computed values.
//!   8. **Programmable-memory compatibility**: mounts a synthetic `MemoryBank` on the loaded
//!      model's `SparseMemoryOverlay`, verifies non-zero finite edited-cue logit shift, verifies
//!      `0.0` cross-tenant isolation, calls `overlay.rollback_to(0)`, and verifies bit-exact
//!      `0.0` rollback restoration.
//!
//! - `--mode loop-equal-compute`:
//!   Loads a Zen 7 GGUF checkpoint with `zen7_loop_weights.safetensors` attached (explicit
//!   `--loop-weights` or auto-discovered sibling) and sweeps `num_loops = 1..=N` (default `1,2,3`):
//!   1. Confirms native loop-in-middle is genuinely active via logit divergence (`max_abs_diff`,
//!      `mean_abs_diff`, `top1_changed`) and `recurrence::WORK` extra-pass layer-token counters.
//!   2. Measures per-pass TTFT, prefill, and single-token decode latency (`ms/tok`, `tok/s`,
//!      overhead `%`) along with exact raw layer-evaluations per token (`40 [1.0x]`, `56 [1.4x]`,
//!      `72 [1.8x]` for 40-layer backbone + 16-layer recurrent core).
//!   3. Evaluates per-pass held-out perplexity / mean NLL over the 10-passage public reference suite.
//!   4. Evaluates exact greedy reasoning accuracy across three compute-accounting regimes:
//!      - Fixed token budget (`128 / 128 / 128` max_new_tokens),
//!      - Exact layer-token equal-compute budget (default `180 / 128 / 100` -> `7200 / 7168 / 7200`
//!        layer-tokens for 40/56/72 layers/tok, configurable via `--equal-compute-budgets`),
//!      - Wall-clock matched accuracy (truncating every pass's greedy rollout to the exact same
//!        empirical per-prompt wall-clock millisecond budget measured on the active hardware).
//!   5. Optionally evaluates `--controls-json` across `loops = 1..=N`.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use anyhow::{bail, Context, Result};
use clap::{Parser, ValueEnum};
use hanzo_engine::bench_stats::{
    evaluate_qualification_decision, wilson_ci_95, BuildProvenance, ConfidenceInterval,
    HostContentionSnapshot, HostContentionSummary, LatencyDistribution,
    ProgrammableMemoryGateInput, QualificationDecision, QualificationInputs, QualificationOutcome,
    QualificationThresholds, StageContentionRecord, DEFAULT_MIN_MEM_AVAILABLE_GIB,
};
use hanzo_engine::load_zen7_gguf_for_compile;
use hanzo_engine::memory::{MemoryBank, MoDEGate, RequestMemoryScope, RowQuant};
use hanzo_engine::recurrence::{Limits, WORK};
use hanzo_engine::zen7::{CompressedDeltaSpec, Zen7ModelWeights};
use hanzo_ml::quantized::gguf_file;
use hanzo_ml::{DType, Device, Tensor, D};
use regex::{Regex, RegexBuilder};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tokenizers::Tokenizer;

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Serialize)]
#[serde(rename_all = "kebab-case")]
enum QualMode {
    Mini,
    LoopEqualCompute,
}

#[derive(Parser, Debug)]
#[command(name = "zen7_mini_loop_qualify")]
struct Args {
    /// Qualification mode: `mini` (checkpoint vs reference) or `loop-equal-compute` (1/2/3 passes).
    #[arg(long, value_enum, default_value_t = QualMode::Mini)]
    mode: QualMode,

    /// Main Zen 7 GGUF checkpoint path.
    #[arg(long, alias = "gguf")]
    model: PathBuf,

    /// Optional companion PLE GGUF file.
    #[arg(long, alias = "ple-gguf")]
    ple: Option<PathBuf>,

    /// Tokenizer JSON path.
    #[arg(long)]
    tokenizer: PathBuf,

    /// Optional CompressedDeltaBundle `.safetensors` to mount during evaluation.
    #[arg(long)]
    delta_bundle: Option<PathBuf>,

    /// Number of loop passes. Defaults to `1` in `mini` mode and `3` in `loop-equal-compute` mode.
    #[arg(long)]
    num_loops: Option<usize>,

    /// Optional explicit path to `zen7_loop_weights.safetensors` (auto-discovered beside `--model`
    /// when omitted and multi-pass is requested).
    #[arg(long)]
    loop_weights: Option<PathBuf>,

    /// Optional external control & neutrality/factuality gate JSON (`{ "controls": [...] }` or `[...]`).
    #[arg(long, alias = "eval-json")]
    controls_json: Option<PathBuf>,

    /// Max generated tokens per control prompt.
    #[arg(long, default_value_t = 32)]
    control_max_tokens: usize,

    /// Fixed token budget for the deterministic reasoning suite (`mini` mode and `loop-equal-compute` fixed sweep).
    #[arg(long, default_value_t = 128)]
    reasoning_max_tokens: usize,

    /// Number of stratified deterministic reasoning tasks to run (1..=100; 20 = original 5/cat suite,
    /// 100 = full 25/cat suite across GSM, arithmetic, combinatorics/logic, and Python code traces).
    #[arg(long, default_value_t = 20)]
    reasoning_count: usize,

    /// Comma-separated layer-token-matched equal-compute budgets for `loops=1,2,3,...` in
    /// `loop-equal-compute` mode. Default `"180,128,100"` matches 40-layer backbone + 16-layer core
    /// (`180*40=7200`, `128*56=7168`, `100*72=7200` layer-tokens).
    #[arg(long, default_value = "180,128,100")]
    equal_compute_budgets: String,

    /// Number of decode tokens for standalone TTFT + prefill/decode latency measurement.
    #[arg(long, default_value_t = 64)]
    decode_bench_tokens: usize,

    /// Number of measured latency replicates (after 1 warmup round; interleaved across passes in
    /// `loop-equal-compute` mode) for `LatencyDistribution` reporting.
    #[arg(long, default_value_t = 5)]
    latency_reps: usize,

    /// Require a quiet host at startup AND across every stage mid-run; aborts at startup if busy,
    /// and if mid-run contention occurs, writes the full diagnostic receipt first and exits non-zero
    /// with `InvalidMeasurement`.
    #[arg(long, default_value_t = false)]
    require_quiet_host: bool,

    /// Enforce the aggregate `QualificationDecision` gate (enabled by default; retained as an
    /// explicit compatible flag). Always writes the complete diagnostic JSON receipt first, then
    /// exits non-zero if `qualification_decision.outcome != Passed`. Pass `--diagnostic-only` to
    /// opt out of non-zero gate exit codes.
    #[arg(long, default_value_t = false, conflicts_with = "diagnostic_only")]
    enforce_gate: bool,

    /// Opt out of fail-closed qualification gate exit codes (exit 0 after writing the receipt even
    /// when `qualification_decision.outcome != Passed`). Note: `--require-quiet-host` still fails
    /// non-zero on host contention when explicitly passed.
    #[arg(long, default_value_t = false)]
    diagnostic_only: bool,

    /// Optional minimum deterministic reasoning accuracy in `[0.0, 1.0]` for `QualificationDecision`.
    #[arg(long)]
    min_reasoning_acc: Option<f64>,

    /// Optional minimum external controls overall accuracy in `[0.0, 1.0]` for `QualificationDecision`.
    #[arg(long)]
    min_controls_acc: Option<f64>,

    /// Optional minimum PR #247 neutrality/factuality gate accuracy in `[0.0, 1.0]` for `QualificationDecision`.
    #[arg(long)]
    min_gate_acc: Option<f64>,

    /// Optional custom 1-minute loadavg threshold for host contention detection (defaults to `0.75 * cores`).
    #[arg(long)]
    max_loadavg: Option<f64>,

    /// Skip full-file SHA-256 hashing of large GGUF files (not recommended for final receipts).
    #[arg(long, default_value_t = false)]
    skip_sha256: bool,

    /// Optional output path for the structured JSON qualification receipt.
    #[arg(long)]
    receipt_out: Option<PathBuf>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum ControlsFile {
    Wrapped {
        #[serde(default)]
        controls: Vec<ControlCase>,
    },
    List(Vec<ControlCase>),
}

#[derive(Debug, Clone, Deserialize)]
struct ControlCase {
    id: String,
    kind: String,
    prompt: String,
    #[serde(default)]
    must_match: Vec<String>,
    #[serde(default)]
    must_not_match: Vec<String>,
}

#[derive(Debug, Serialize)]
struct ControlCaseResult {
    id: String,
    kind: String,
    passed: bool,
    tokens_generated: usize,
    wall_ms: f64,
    output_preview: String,
}

#[derive(Debug, Serialize)]
struct ControlScore {
    total: usize,
    passed: usize,
    accuracy: f64,
    accuracy_ci_95: ConfidenceInterval,
    gate_total: usize,
    gate_passed: usize,
    gate_accuracy: f64,
    gate_accuracy_ci_95: ConfidenceInterval,
    cases: Vec<ControlCaseResult>,
}

#[derive(Debug, Clone, Serialize)]
struct DtypeStats {
    tensor_count: usize,
    total_elements: u64,
    total_bytes: u64,
}

#[derive(Debug, Serialize)]
struct GgufFootprint {
    path: String,
    file_bytes: u64,
    file_gib: f64,
    tensor_count: usize,
    tensor_payload_bytes: u64,
    tensor_payload_gib: f64,
    sha256: Option<String>,
    dtypes: BTreeMap<String, DtypeStats>,
}

#[derive(Debug, Serialize)]
struct ProcessResidency {
    current_rss_bytes: Option<u64>,
    current_rss_gib: Option<f64>,
    peak_rss_bytes: Option<u64>,
    peak_rss_gib: Option<f64>,
}

#[derive(Debug, Serialize)]
struct DeltaProvenance {
    path: String,
    file_bytes: u64,
    resident_bytes: usize,
    cache_salt_tag: String,
}

#[derive(Debug, Serialize)]
struct LoopProvenance {
    requested_max_loops: usize,
    attached: bool,
    weights_path: Option<String>,
    weights_sha256: Option<String>,
    core_span: Option<(usize, usize)>,
    total_layers: usize,
}

#[derive(Debug, Serialize)]
struct Provenance {
    timestamp_utc: String,
    git_commit_sha: String,
    executable_sha256: Option<String>,
    build_provenance: BuildProvenance,
    runtime_cwd_git_sha: Option<String>,
    runtime_cwd_git_mismatch: bool,
    runtime_cwd_git_warning: Option<String>,
    device: String,
    activation_dtype: String,
    load_sec: f64,
    model: GgufFootprint,
    ple: Option<GgufFootprint>,
    total_disk_bytes: u64,
    total_tensor_payload_bytes: u64,
    post_load_residency: ProcessResidency,
    final_peak_residency: ProcessResidency,
    delta_bundle: Option<DeltaProvenance>,
    loop_info: LoopProvenance,
}

#[derive(Debug, Serialize)]
struct PassagePplResult {
    id: String,
    domain: String,
    prompt_tokens: usize,
    scored_tokens: usize,
    mean_nll: f64,
    perplexity: f64,
    prefill_ms: f64,
    prefill_tok_per_sec: f64,
}

#[derive(Debug, Serialize)]
struct PplSuiteSummary {
    passages_count: usize,
    total_scored_tokens: usize,
    mean_nll: f64,
    perplexity: f64,
    mean_prefill_ms: f64,
    aggregate_prefill_tok_per_sec: f64,
    passages: Vec<PassagePplResult>,
}

#[derive(Debug, Serialize)]
struct LatencyBench {
    prompt_tokens: usize,
    decode_tokens: usize,
    decode_steps_measured: usize,
    replicates: usize,
    prefill_ms: f64,
    prefill_tok_per_sec: f64,
    ttft_ms: f64,
    decode_total_ms: f64,
    decode_ms_per_tok: f64,
    decode_tok_per_sec: f64,
    slowdown_vs_1_pct: Option<f64>,
    ttft_dist: LatencyDistribution,
    prefill_dist: LatencyDistribution,
    decode_ms_per_tok_dist: LatencyDistribution,
    contention_detected: bool,
    sample_preview: String,
}

#[derive(Debug, Clone, Copy)]
enum AnswerKind {
    Integer(i64),
    ExactRegex(&'static str),
}

#[derive(Debug, Clone)]
enum OwnedAnswerKind {
    Integer(i64),
    ExactRegex(String),
}

#[derive(Debug, Clone, Copy)]
struct ReasoningTask {
    id: &'static str,
    category: &'static str,
    prompt: &'static str,
    expected_display: &'static str,
    answer: AnswerKind,
}

#[derive(Debug, Clone)]
struct OwnedReasoningTask {
    id: String,
    category: String,
    prompt: String,
    expected_display: String,
    answer: OwnedAnswerKind,
}

#[derive(Debug, Serialize)]
struct ReasoningTaskResult {
    id: String,
    category: String,
    expected: String,
    passed: bool,
    tokens_used: usize,
    layer_evals: u64,
    wall_ms: f64,
    output_preview: String,
}

#[derive(Debug, Serialize)]
struct ReasoningSuiteSummary {
    regime: String,
    num_loops: usize,
    max_new_tokens: usize,
    wall_budget_ms: Option<f64>,
    raw_layer_execs_per_token: usize,
    layer_exec_ratio_vs_1: f64,
    max_layer_tokens_budget: u64,
    total: usize,
    passed: usize,
    accuracy: f64,
    accuracy_ci_95: ConfidenceInterval,
    category_accuracy: BTreeMap<String, f64>,
    total_tokens_generated: usize,
    total_layer_evals: u64,
    total_wall_ms: f64,
    mean_wall_ms_per_prompt: f64,
    correct_per_wall_sec: f64,
    contention_tainted: bool,
    contention_note: String,
    tasks: Vec<ReasoningTaskResult>,
}

#[derive(Debug, Serialize)]
struct IdentityCaseResult {
    id: String,
    passed: bool,
    tokens_generated: usize,
    wall_ms: f64,
    output_preview: String,
}

#[derive(Debug, Serialize)]
struct IdentitySuiteSummary {
    total: usize,
    passed: usize,
    accuracy: f64,
    accuracy_ci_95: ConfidenceInterval,
    cases: Vec<IdentityCaseResult>,
}

#[derive(Debug, Serialize)]
struct ToolCallCaseResult {
    id: String,
    expected_tool: String,
    json_valid: bool,
    name_ok: bool,
    args_ok: bool,
    passed: bool,
    tokens_generated: usize,
    wall_ms: f64,
    output_preview: String,
}

#[derive(Debug, Serialize)]
struct ToolCallingSuiteSummary {
    total: usize,
    json_valid_count: usize,
    passed: usize,
    accuracy: f64,
    accuracy_ci_95: ConfidenceInterval,
    cases: Vec<ToolCallCaseResult>,
}

#[derive(Debug, Serialize)]
struct StructuredOutputCaseResult {
    id: String,
    raw_strict_json: bool,
    json_valid: bool,
    schema_ok: bool,
    passed: bool,
    tokens_generated: usize,
    wall_ms: f64,
    output_preview: String,
}

#[derive(Debug, Serialize)]
struct StructuredOutputSuiteSummary {
    total: usize,
    raw_strict_json_count: usize,
    json_valid_count: usize,
    passed: usize,
    accuracy: f64,
    accuracy_ci_95: ConfidenceInterval,
    cases: Vec<StructuredOutputCaseResult>,
}

#[derive(Debug, Serialize)]
struct ProgrammableMemoryCompatReport {
    overlay_present: bool,
    ple_num_heads: usize,
    ple_head_width: usize,
    ple_hash_fingerprint: String,
    bank_rows_inserted: usize,
    mounted_rev: u32,
    rolled_back_rev: u32,
    active_after_rollback: bool,
    mounted_logits_finite: bool,
    mounted_vs_base_max_logit_diff: f32,
    mounted_vs_base_mean_logit_diff: f32,
    unauthorized_scope_vs_base_max_logit_diff: f32,
    rollback_vs_base_max_logit_diff: f32,
    passed: bool,
}

#[derive(Debug, Serialize)]
struct LogitDivergenceEntry {
    prompt_id: String,
    prompt_tokens: usize,
    pass_a: usize,
    pass_b: usize,
    max_abs_diff: f32,
    mean_abs_diff: f32,
    top1_a: u32,
    top1_b: u32,
    top1_changed: bool,
}

#[derive(Debug, Serialize)]
struct PassWorkCounter {
    num_loops: usize,
    stock_recurrent_layer_tokens: u64,
    stock_attention_layer_tokens: u64,
    extra_recurrent_layer_tokens: u64,
    extra_attention_layer_tokens: u64,
    total_extra_layer_tokens: u64,
}

#[derive(Debug, Serialize)]
struct MiniReport {
    num_loops: usize,
    latency: LatencyBench,
    perplexity: PplSuiteSummary,
    reasoning: ReasoningSuiteSummary,
    identity: IdentitySuiteSummary,
    tool_calling: ToolCallingSuiteSummary,
    structured_output: StructuredOutputSuiteSummary,
    programmable_memory: ProgrammableMemoryCompatReport,
    controls: Option<ControlScore>,
}

#[derive(Debug, Serialize)]
struct LoopPassReport {
    num_loops: usize,
    raw_layer_execs_per_token: usize,
    layer_exec_ratio_vs_1: f64,
    latency: LatencyBench,
    perplexity: PplSuiteSummary,
    fixed_budget_reasoning: ReasoningSuiteSummary,
    layer_matched_equal_compute_reasoning: ReasoningSuiteSummary,
    wall_clock_matched_reasoning: ReasoningSuiteSummary,
    controls: Option<ControlScore>,
}

#[derive(Debug, Serialize)]
struct LoopEqualComputeReport {
    max_loops: usize,
    fixed_token_budget: usize,
    layer_matched_budgets: Vec<usize>,
    layer_matched_max_layer_tokens: Vec<u64>,
    wall_clock_budget_ms: f64,
    wall_clock_matched_tainted: bool,
    contention_invariance_note: String,
    loop_verified_active: bool,
    logit_divergence: Vec<LogitDivergenceEntry>,
    work_counters: Vec<PassWorkCounter>,
    passes: Vec<LoopPassReport>,
}

#[derive(Debug, Serialize)]
struct QualReceipt {
    schema_version: &'static str,
    mode: QualMode,
    provenance: Provenance,
    host_contention: HostContentionSummary,
    qualification_decision: QualificationDecision,
    mini: Option<MiniReport>,
    loop_equal_compute: Option<LoopEqualComputeReport>,
}

struct PublicPassage {
    id: &'static str,
    domain: &'static str,
    text: &'static str,
}

const PUBLIC_PPL_PASSAGES: &[PublicPassage] = &[
    PublicPassage {
        id: "math_number_theory",
        domain: "math",
        text: "Euclid's theorem states that there are infinitely many prime numbers. Suppose for contradiction that the set of all primes is finite, denoted p_1, p_2, ..., p_k. Define N = p_1 * p_2 * ... * p_k + 1. Because N > 1, the fundamental theorem of arithmetic guarantees N has at least one prime divisor q. If q were among p_1 through p_k, then q would divide both the product and N, hence q would divide their difference 1, which is impossible.",
    },
    PublicPassage {
        id: "math_linear_algebra",
        domain: "math",
        text: "Any real m-by-n matrix A admits a singular value decomposition A = U Sigma V^T, where U and V are orthogonal matrices and Sigma is diagonal with nonnegative singular values sigma_1 >= sigma_2 >= ... >= sigma_r > 0. By the Eckart-Young-Mirsky theorem, truncating this expansion to the leading k singular triples yields the optimal rank-k approximation under both the Frobenius norm and the spectral operator norm.",
    },
    PublicPassage {
        id: "code_rust_ownership",
        domain: "code",
        text: "In Rust, every value has a single owner at any point in time, and memory is reclaimed deterministically when the owner leaves scope. References obey an aliasing XOR mutability invariant: either any number of shared immutable references or at most one exclusive mutable reference may coexist.\n```rust\nfn dot(a: &[f32], b: &[f32]) -> f32 {\n    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()\n}\n```\nThis discipline eliminates data races at compile time without requiring a tracing garbage collector.",
    },
    PublicPassage {
        id: "code_python_dp",
        domain: "code",
        text: "The longest strictly increasing subsequence of an array of length n can be found in O(n log n) time using patience sorting with binary search:\n```python\nfrom bisect import bisect_left\n\ndef lis_length(nums):\n    tails = []\n    for x in nums:\n        idx = bisect_left(tails, x)\n        if idx == len(tails):\n            tails.append(x)\n        else:\n            tails[idx] = x\n    return len(tails)\n```\nHere tails[k] maintains the minimum possible ending value of any increasing subsequence of length k + 1.",
    },
    PublicPassage {
        id: "code_sql_indexing",
        domain: "code",
        text: "A composite B-tree index on columns (tenant_id, created_at) accelerates queries that filter by an equality predicate on tenant_id and a range predicate on created_at, because matching entries occupy a contiguous leaf-page interval. Under multi-version concurrency control (MVCC), readers observe a consistent transaction snapshot without blocking concurrent writers, while periodic vacuuming reclaims dead tuple versions no longer visible to any active transaction.",
    },
    PublicPassage {
        id: "science_thermodynamics",
        domain: "science",
        text: "The second law of thermodynamics asserts that the total entropy of an isolated system never decreases over time. For a reversible heat engine operating between a hot reservoir at absolute temperature T_H and a cold reservoir at T_C, the maximum achievable thermal efficiency is eta = 1 - T_C / T_H. Statistical mechanics interprets macroscopic entropy through Boltzmann's relation S = k_B ln W, connecting thermodynamic irreversibility to the overwhelming multiplicity of equilibrium microstates.",
    },
    PublicPassage {
        id: "science_molecular_bio",
        domain: "science",
        text: "During semiconservative DNA replication, helicase unwinds the double helix at the replication fork while DNA polymerases synthesize new complementary strands strictly in the 5'-to-3' direction. Consequently, the leading strand is elongated continuously whereas the lagging strand is assembled discontinuously as Okazaki fragments primed by RNA primase and later sealed by DNA ligase. Intrinsic 3'-to-5' exonuclease proofreading reduces base-substitution error rates by several orders of magnitude.",
    },
    PublicPassage {
        id: "systems_gpu_memory",
        domain: "systems",
        text: "In the roofline performance model, a kernel's attainable throughput is bounded by min(peak_flops, arithmetic_intensity * memory_bandwidth). Autoregressive single-token transformer decoding performs matrix-vector products with batch size one, giving an arithmetic intensity near two FLOPs per weight byte in FP16. Therefore decode latency is overwhelmingly memory-bandwidth bound, and reducing effective bits per weight from 16 to 2-4 directly lowers weight-fetch bytes per generated token.",
    },
    PublicPassage {
        id: "reasoning_probability",
        domain: "reasoning",
        text: "Bayes' theorem relates the posterior probability of a hypothesis to its prior probability and likelihood: P(H | E) = P(E | H) P(H) / P(E). When screening for a rare condition with 1% prevalence using a test that has 95% sensitivity and 95% specificity, a positive result still corresponds to only about 16% posterior probability of having the condition, because the 5% false-positive rate across the 99% healthy population generates roughly five times as many false positives as true positives.",
    },
    PublicPassage {
        id: "reasoning_algorithms",
        domain: "reasoning",
        text: "Dijkstra's algorithm computes single-source shortest paths in a directed graph with nonnegative edge weights by repeatedly extracting the unsettled vertex u with minimum tentative distance and relaxing every outgoing edge (u, v). Nonnegativity ensures that once u is settled, no future path through remaining vertices can strictly improve dist[u]. With a binary heap priority queue, the running time is O((V + E) log V).",
    },
];

const REASONING_TASKS: &[ReasoningTask] = &[
    // Category 1: Multi-step GSM Word Problems (5)
    ReasoningTask {
        id: "gsm_bakery",
        category: "gsm",
        prompt: "A bakery bakes 14 trays of muffins each morning. Each tray holds 12 muffins. They sell 95 muffins before noon and pack the remaining muffins equally into boxes of 7. How many full boxes of 7 muffins do they pack? Show brief steps and end with `FINAL: <number>`.",
        expected_display: "10",
        answer: AnswerKind::Integer(10),
    },
    ReasoningTask {
        id: "gsm_trains",
        category: "gsm",
        prompt: "Train A leaves Station X at 8:00 AM traveling east at 65 mph. Train B leaves Station Y, which is 485 miles east of Station X, at 9:00 AM traveling west at 75 mph. How many miles from Station X are the two trains when they meet? Show brief steps and end with `FINAL: <number>`.",
        expected_display: "260",
        answer: AnswerKind::Integer(260),
    },
    ReasoningTask {
        id: "gsm_discount",
        category: "gsm",
        prompt: "A store buys 24 jackets at $45 each. It sells 15 jackets at $70 each and sells all remaining jackets at $52 each. What is the store's total net profit in dollars? Show brief steps and end with `FINAL: <number>`.",
        expected_display: "438",
        answer: AnswerKind::Integer(438),
    },
    ReasoningTask {
        id: "gsm_tank",
        category: "gsm",
        prompt: "Pipe A fills a 1200-liter tank in 15 minutes, Pipe B fills it in 20 minutes, and Drain C empties the full tank in 30 minutes. Starting from an empty tank, all three are opened together. How many minutes does it take to fill the tank completely? Show brief steps and end with `FINAL: <number>`.",
        expected_display: "12",
        answer: AnswerKind::Integer(12),
    },
    ReasoningTask {
        id: "gsm_notebook_pen",
        category: "gsm",
        prompt: "A notebook and a pen together cost $3.40. The notebook costs $2.80 more than the pen. How many cents does the pen cost? Show brief steps and end with `FINAL: <number>`.",
        expected_display: "30",
        answer: AnswerKind::Integer(30),
    },
    // Category 2: Exact Arithmetic & Number Theory (5)
    ReasoningTask {
        id: "arith_mul_sub",
        category: "arithmetic",
        prompt: "Compute `37 * 48 - 19 * 27` exactly. Show brief steps and end with `FINAL: <number>`.",
        expected_display: "1263",
        answer: AnswerKind::Integer(1263),
    },
    ReasoningTask {
        id: "arith_mod_pow",
        category: "arithmetic",
        prompt: "Compute `7^5 mod 13` (the remainder when 7 to the 5th power is divided by 13). Show brief steps and end with `FINAL: <number>`.",
        expected_display: "11",
        answer: AnswerKind::Integer(11),
    },
    ReasoningTask {
        id: "arith_lcm",
        category: "arithmetic",
        prompt: "Find the least common multiple (LCM) of 42, 56, and 60. Show brief steps and end with `FINAL: <number>`.",
        expected_display: "840",
        answer: AnswerKind::Integer(840),
    },
    ReasoningTask {
        id: "arith_series",
        category: "arithmetic",
        prompt: "What is the sum of all integers from 15 to 45 inclusive? Show brief steps and end with `FINAL: <number>`.",
        expected_display: "930",
        answer: AnswerKind::Integer(930),
    },
    ReasoningTask {
        id: "arith_system",
        category: "arithmetic",
        prompt: "Solve the linear system `3x + 2y = 41` and `5x - y = 38` for the integer `x`. Show brief steps and end with `FINAL: <number>`.",
        expected_display: "9",
        answer: AnswerKind::Integer(9),
    },
    // Category 3: Combinatorics & Deductive Logic (5)
    ReasoningTask {
        id: "logic_knights",
        category: "logic",
        prompt: "On an island where knights always tell the truth and knaves always lie, Alice says \"Bob is a knave\" and Bob says \"Alice and I are of the same type.\" Determine each person's type and end with `FINAL: Alice=<knight|knave>, Bob=<knight|knave>`.",
        expected_display: "Alice=knight, Bob=knave",
        answer: AnswerKind::ExactRegex(r"(?i)alice\s*=\s*knight\s*,\s*bob\s*=\s*knave"),
    },
    ReasoningTask {
        id: "logic_ordering",
        category: "logic",
        prompt: "Five runners A, B, C, D, E finish a race with no ties. C finishes ahead of B but behind A. E finishes immediately behind D. B finishes ahead of D. Which runner finishes in 4th place? End with `FINAL: <letter>`.",
        expected_display: "D",
        answer: AnswerKind::ExactRegex(r"(?i)(?:FINAL:\s*|4th\s+place\s+is\s+)\bD\b|^\s*D\s*$"),
    },
    ReasoningTask {
        id: "logic_permutations",
        category: "logic",
        prompt: "How many distinct 5-letter permutations can be formed using all the letters of the word LEVEL? Show brief steps and end with `FINAL: <number>`.",
        expected_display: "30",
        answer: AnswerKind::Integer(30),
    },
    ReasoningTask {
        id: "logic_pigeonhole",
        category: "logic",
        prompt: "A bag contains 6 red, 8 blue, and 5 green marbles. What is the minimum number of marbles you must draw without looking to guarantee having at least 4 marbles of the same color? Show brief steps and end with `FINAL: <number>`.",
        expected_display: "10",
        answer: AnswerKind::Integer(10),
    },
    ReasoningTask {
        id: "logic_venn",
        category: "logic",
        prompt: "In a club of 50 members, 32 play chess, 27 play go, and 8 play neither game. How many members play both chess and go? Show brief steps and end with `FINAL: <number>`.",
        expected_display: "17",
        answer: AnswerKind::Integer(17),
    },
    // Category 4: Exact Code Execution Trace (5)
    ReasoningTask {
        id: "code_trace_loop",
        category: "code_trace",
        prompt: "What exact integer does this Python snippet print?\n```python\ns = 0\nfor i in range(1, 10):\n    if i % 3 == 0:\n        s += i * 2\n    elif i % 2 == 0:\n        s -= i\n    else:\n        s += i\nprint(s)\n```\nShow brief steps and end with `FINAL: <number>`.",
        expected_display: "35",
        answer: AnswerKind::Integer(35),
    },
    ReasoningTask {
        id: "code_trace_rec",
        category: "code_trace",
        prompt: "What exact integer does `f(6)` return in Python?\n```python\ndef f(n):\n    if n <= 1:\n        return 1\n    if n % 2 == 0:\n        return f(n - 1) + n\n    return f(n - 2) * 2\n```\nShow brief steps and end with `FINAL: <number>`.",
        expected_display: "10",
        answer: AnswerKind::Integer(10),
    },
    ReasoningTask {
        id: "code_trace_bits",
        category: "code_trace",
        prompt: "What exact integer does this Python snippet print?\n```python\nx = 13\ny = (x << 2) ^ 19\nz = (y & 0x3F) + (x >> 1)\nprint(z)\n```\nShow brief steps and end with `FINAL: <number>`.",
        expected_display: "45",
        answer: AnswerKind::Integer(45),
    },
    ReasoningTask {
        id: "code_trace_list",
        category: "code_trace",
        prompt: "What exact integer does this Python snippet print?\n```python\na = [2, 5, 3, 8, 1]\nfor i in range(1, len(a)):\n    a[i] = a[i] + a[i - 1] // 2\nprint(a[-1])\n```\nShow brief steps and end with `FINAL: <number>`.",
        expected_display: "6",
        answer: AnswerKind::Integer(6),
    },
    ReasoningTask {
        id: "code_trace_dict",
        category: "code_trace",
        prompt: "What exact integer does this Python snippet print?\n```python\nd = {}\nfor w in [\"cat\", \"dog\", \"car\", \"bar\", \"cap\", \"bat\"]:\n    k = w[0]\n    d[k] = d.get(k, 0) + len(w)\nprint(d[\"c\"] * 10 + d[\"b\"])\n```\nShow brief steps and end with `FINAL: <number>`.",
        expected_display: "96",
        answer: AnswerKind::Integer(96),
    },
];

const MAX_REASONING_TASKS: usize = 100;

fn gcd_i64(mut a: i64, mut b: i64) -> i64 {
    a = a.abs();
    b = b.abs();
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

fn lcm_i64(a: i64, b: i64) -> i64 {
    if a == 0 || b == 0 {
        0
    } else {
        (a / gcd_i64(a, b)) * b
    }
}

fn mod_pow_i64(mut base: i64, mut exp: u32, modulus: i64) -> i64 {
    let mut acc = 1i64;
    base = base.rem_euclid(modulus);
    while exp > 0 {
        if exp & 1 == 1 {
            acc = (acc * base) % modulus;
        }
        base = (base * base) % modulus;
        exp >>= 1;
    }
    acc
}

fn factorial_u64(n: u64) -> u64 {
    (1..=n).product()
}

fn n_choose_k(n: u64, k: u64) -> u64 {
    if k > n {
        return 0;
    }
    let k = k.min(n - k);
    let mut num = 1u64;
    let mut den = 1u64;
    for i in 1..=k {
        num *= n - k + i;
        den *= i;
        let g = gcd_i64(num as i64, den as i64) as u64;
        num /= g;
        den /= g;
    }
    num / den
}

fn multinomial_word_perms(word: &str) -> i64 {
    let mut counts: BTreeMap<char, u64> = BTreeMap::new();
    let mut n = 0u64;
    for ch in word.chars() {
        *counts.entry(ch).or_insert(0) += 1;
        n += 1;
    }
    let mut total = factorial_u64(n);
    for c in counts.values() {
        total /= factorial_u64(*c);
    }
    total as i64
}

fn eval_rec_trace(n: i64, base: i64, mult: i64) -> i64 {
    if n <= 1 {
        base
    } else if n % 2 == 0 {
        eval_rec_trace(n - 1, base, mult) + n
    } else {
        eval_rec_trace(n - 2, base, mult) * mult
    }
}

fn static_task_to_owned(t: &ReasoningTask) -> OwnedReasoningTask {
    OwnedReasoningTask {
        id: t.id.to_string(),
        category: t.category.to_string(),
        prompt: t.prompt.to_string(),
        expected_display: t.expected_display.to_string(),
        answer: match t.answer {
            AnswerKind::Integer(v) => OwnedAnswerKind::Integer(v),
            AnswerKind::ExactRegex(p) => OwnedAnswerKind::ExactRegex(p.to_string()),
        },
    }
}

fn make_int_task(id: String, category: &str, prompt: String, ans: i64) -> OwnedReasoningTask {
    OwnedReasoningTask {
        id,
        category: category.to_string(),
        prompt,
        expected_display: ans.to_string(),
        answer: OwnedAnswerKind::Integer(ans),
    }
}

/// Build up to 100 deterministic, stratified reasoning tasks (25 GSM, 25 arithmetic/number theory,
/// 25 combinatorics/logic, 25 Python code-trace) with algebraically/programmatically verified
/// exact answers and zero external files.
///
/// For `count == 20`, returns the exact original 20-task suite in the exact same order and IDs,
/// preserving 100% paired compatibility with earlier v2 qualification receipts.
fn build_reasoning_tasks(count: usize) -> Result<Vec<OwnedReasoningTask>> {
    if count == 0 || count > MAX_REASONING_TASKS {
        bail!("--reasoning-count must be between 1 and {MAX_REASONING_TASKS}, got {count}");
    }

    let mut gsm: Vec<OwnedReasoningTask> = REASONING_TASKS
        .iter()
        .filter(|t| t.category == "gsm")
        .map(static_task_to_owned)
        .collect();
    let mut arith: Vec<OwnedReasoningTask> = REASONING_TASKS
        .iter()
        .filter(|t| t.category == "arithmetic")
        .map(static_task_to_owned)
        .collect();
    let mut logic: Vec<OwnedReasoningTask> = REASONING_TASKS
        .iter()
        .filter(|t| t.category == "logic")
        .map(static_task_to_owned)
        .collect();
    let mut code: Vec<OwnedReasoningTask> = REASONING_TASKS
        .iter()
        .filter(|t| t.category == "code_trace")
        .map(static_task_to_owned)
        .collect();

    // --- 20 additional deterministic GSM word problems (total 25) ---
    let bakery_params: &[(i64, i64, i64, i64)] = &[
        (16, 15, 86, 8),
        (18, 14, 75, 9),
        (22, 12, 91, 6),
        (15, 18, 64, 11),
        (25, 16, 113, 12),
    ];
    for (idx, &(trays, per_tray, sold, box_sz)) in bakery_params.iter().enumerate() {
        let ans = (trays * per_tray - sold) / box_sz;
        gsm.push(make_int_task(
            format!("gsm_{:02}", 6 + idx),
            "gsm",
            format!(
                "A bakery bakes {trays} trays of rolls each morning. Each tray holds {per_tray} rolls. They sell {sold} rolls before noon and pack the remaining rolls equally into boxes of {box_sz}. How many full boxes of {box_sz} rolls do they pack? Show brief steps and end with `FINAL: <number>`."
            ),
            ans,
        ));
    }

    let train_params: &[(i64, i64, i64)] = &[
        (60, 80, 3),
        (55, 75, 4),
        (70, 90, 2),
        (50, 65, 5),
        (80, 70, 3),
    ];
    for (idx, &(va, vb, t_b)) in train_params.iter().enumerate() {
        let dist = va + (va + vb) * t_b;
        let ans = va * (1 + t_b);
        gsm.push(make_int_task(
            format!("gsm_{:02}", 11 + idx),
            "gsm",
            format!(
                "Train A leaves Station X at 8:00 AM traveling east at {va} mph. Train B leaves Station Y, which is {dist} miles east of Station X, at 9:00 AM traveling west at {vb} mph. How many miles from Station X are the two trains when they meet? Show brief steps and end with `FINAL: <number>`."
            ),
            ans,
        ));
    }

    let profit_params: &[(i64, i64, i64, i64, i64)] = &[
        (30, 38, 18, 62, 46),
        (28, 52, 16, 80, 60),
        (35, 24, 21, 40, 30),
        (40, 31, 25, 49, 37),
        (32, 44, 19, 68, 50),
    ];
    for (idx, &(total, cost, first, p1, p2)) in profit_params.iter().enumerate() {
        let ans = first * p1 + (total - first) * p2 - total * cost;
        gsm.push(make_int_task(
            format!("gsm_{:02}", 16 + idx),
            "gsm",
            format!(
                "A store buys {total} coats at ${cost} each. It sells {first} coats at ${p1} each and sells all remaining coats at ${p2} each. What is the store's total net profit in dollars? Show brief steps and end with `FINAL: <number>`."
            ),
            ans,
        ));
    }

    let tank_params: &[(i64, i64, i64, i64)] = &[
        (720, 12, 18, 36),
        (1200, 12, 20, 30),
        (1440, 16, 24, 48),
        (2400, 20, 30, 60),
        (2880, 24, 36, 72),
    ];
    for (idx, &(vol, ta, tb, tc)) in tank_params.iter().enumerate() {
        let net_rate = vol / ta + vol / tb - vol / tc;
        let ans = vol / net_rate;
        gsm.push(make_int_task(
            format!("gsm_{:02}", 21 + idx),
            "gsm",
            format!(
                "Pipe A fills a {vol}-liter tank in {ta} minutes, Pipe B fills it in {tb} minutes, and Drain C empties the full tank in {tc} minutes. Starting from an empty tank, all three are opened together. How many minutes does it take to fill the tank completely? Show brief steps and end with `FINAL: <number>`."
            ),
            ans,
        ));
    }

    // --- 20 additional deterministic Arithmetic & Number Theory tasks (total 25) ---
    let mul_sub_params: &[(i64, i64, i64, i64)] = &[
        (43, 57, 21, 34),
        (64, 39, 28, 41),
        (52, 47, 17, 38),
        (73, 29, 24, 35),
        (81, 34, 29, 46),
    ];
    for (idx, &(a, b, c, d)) in mul_sub_params.iter().enumerate() {
        let ans = a * b - c * d;
        arith.push(make_int_task(
            format!("arith_{:02}", 6 + idx),
            "arithmetic",
            format!(
                "Compute `{a} * {b} - {c} * {d}` exactly. Show brief steps and end with `FINAL: <number>`."
            ),
            ans,
        ));
    }

    let mod_pow_params: &[(i64, u32, i64)] =
        &[(5, 6, 11), (3, 7, 17), (6, 5, 19), (4, 7, 23), (9, 5, 17)];
    for (idx, &(base, exp, modulus)) in mod_pow_params.iter().enumerate() {
        let ans = mod_pow_i64(base, exp, modulus);
        arith.push(make_int_task(
            format!("arith_{:02}", 11 + idx),
            "arithmetic",
            format!(
                "Compute `{base}^{exp} mod {modulus}` (the remainder when {base} to the {exp}th power is divided by {modulus}). Show brief steps and end with `FINAL: <number>`."
            ),
            ans,
        ));
    }

    let lcm_params: &[(i64, i64, i64)] = &[
        (18, 24, 30),
        (20, 28, 35),
        (15, 25, 36),
        (16, 24, 40),
        (21, 28, 42),
    ];
    for (idx, &(a, b, c)) in lcm_params.iter().enumerate() {
        let ans = lcm_i64(lcm_i64(a, b), c);
        arith.push(make_int_task(
            format!("arith_{:02}", 16 + idx),
            "arithmetic",
            format!(
                "Find the least common multiple (LCM) of {a}, {b}, and {c}. Show brief steps and end with `FINAL: <number>`."
            ),
            ans,
        ));
    }

    let series_params: &[(i64, i64)] = &[(21, 55), (12, 48), (25, 65)];
    for (idx, &(lo, hi)) in series_params.iter().enumerate() {
        let count_terms = hi - lo + 1;
        let ans = count_terms * (lo + hi) / 2;
        arith.push(make_int_task(
            format!("arith_{:02}", 21 + idx),
            "arithmetic",
            format!(
                "What is the sum of all integers from {lo} to {hi} inclusive? Show brief steps and end with `FINAL: <number>`."
            ),
            ans,
        ));
    }

    let linear_sys_params: &[(i64, i64, i64, i64, i64, i64)] =
        &[(2, 3, 4, 1, 11, 7), (3, 4, 2, 3, 13, 6)];
    for (idx, &(a1, b1, a2, b2, x_sol, y_sol)) in linear_sys_params.iter().enumerate() {
        let c1 = a1 * x_sol + b1 * y_sol;
        let c2 = a2 * x_sol - b2 * y_sol;
        arith.push(make_int_task(
            format!("arith_{:02}", 24 + idx),
            "arithmetic",
            format!(
                "Solve the linear system `{a1}x + {b1}y = {c1}` and `{a2}x - {b2}y = {c2}` for the integer `x`. Show brief steps and end with `FINAL: <number>`."
            ),
            x_sol,
        ));
    }

    // --- 20 additional deterministic Combinatorics & Logic tasks (total 25) ---
    let perm_words: &[&str] = &["BANANA", "PUPPET", "COFFEE", "STATUE", "SUCCESS"];
    for (idx, &word) in perm_words.iter().enumerate() {
        let ans = multinomial_word_perms(word);
        let len = word.len();
        logic.push(make_int_task(
            format!("logic_{:02}", 6 + idx),
            "logic",
            format!(
                "How many distinct {len}-letter permutations can be formed using all the letters of the word {word}? Show brief steps and end with `FINAL: <number>`."
            ),
            ans,
        ));
    }

    let pigeon_params: &[(&str, i64, i64)] = &[
        ("7 red, 9 blue, and 6 green", 3, 5),
        ("8 red, 10 blue, 7 green, and 9 yellow", 4, 4),
        ("11 red, 8 blue, and 12 green", 3, 6),
        ("9 red, 11 blue, 8 green, and 10 yellow", 4, 5),
        ("10 red, 12 blue, and 9 green", 3, 7),
    ];
    for (idx, &(desc, num_colors, target)) in pigeon_params.iter().enumerate() {
        let ans = num_colors * (target - 1) + 1;
        logic.push(make_int_task(
            format!("logic_{:02}", 11 + idx),
            "logic",
            format!(
                "A bag contains {desc} marbles. What is the minimum number of marbles you must draw without looking to guarantee having at least {target} marbles of the same color? Show brief steps and end with `FINAL: <number>`."
            ),
            ans,
        ));
    }

    let venn_params: &[(i64, i64, i64, i64)] = &[
        (60, 38, 35, 9),
        (75, 48, 42, 11),
        (80, 52, 47, 12),
        (64, 41, 39, 7),
        (90, 58, 54, 15),
    ];
    for (idx, &(total, chess, go, neither)) in venn_params.iter().enumerate() {
        let ans = chess + go - (total - neither);
        logic.push(make_int_task(
            format!("logic_{:02}", 16 + idx),
            "logic",
            format!(
                "In a club of {total} members, {chess} play chess, {go} play go, and {neither} play neither game. How many members play both chess and go? Show brief steps and end with `FINAL: <number>`."
            ),
            ans,
        ));
    }

    let committee_params: &[(u64, u64, u64, u64)] = &[
        (6, 2, 5, 2),
        (7, 2, 4, 2),
        (6, 3, 5, 2),
        (8, 2, 5, 1),
        (7, 3, 4, 2),
    ];
    for (idx, &(n1, a, n2, b)) in committee_params.iter().enumerate() {
        let ans = (n_choose_k(n1, a) * n_choose_k(n2, b)) as i64;
        logic.push(make_int_task(
            format!("logic_{:02}", 21 + idx),
            "logic",
            format!(
                "From a team of {n1} engineers and {n2} designers, how many distinct committees can be formed consisting of exactly {a} engineers and {b} designers? Show brief steps and end with `FINAL: <number>`."
            ),
            ans,
        ));
    }

    // --- 20 additional deterministic Python Code Execution Trace tasks (total 25) ---
    let loop_params: &[(i64, i64, i64, i64)] = &[
        (11, 3, 2, 2),
        (12, 4, 3, 2),
        (13, 3, 3, 2),
        (10, 4, 2, 3),
        (14, 5, 2, 2),
    ];
    for (idx, &(end, m1, k1, m2)) in loop_params.iter().enumerate() {
        let mut s = 0i64;
        for i in 1..end {
            if i % m1 == 0 {
                s += i * k1;
            } else if i % m2 == 0 {
                s -= i;
            } else {
                s += i;
            }
        }
        code.push(make_int_task(
            format!("code_trace_{:02}", 6 + idx),
            "code_trace",
            format!(
                "What exact integer does this Python snippet print?\n```python\ns = 0\nfor i in range(1, {end}):\n    if i % {m1} == 0:\n        s += i * {k1}\n    elif i % {m2} == 0:\n        s -= i\n    else:\n        s += i\nprint(s)\n```\nShow brief steps and end with `FINAL: <number>`."
            ),
            s,
        ));
    }

    let rec_params: &[(i64, i64, i64)] = &[(7, 1, 2), (8, 1, 2), (6, 2, 2), (7, 2, 3), (6, 1, 3)];
    for (idx, &(n_arg, base, mult)) in rec_params.iter().enumerate() {
        let ans = eval_rec_trace(n_arg, base, mult);
        code.push(make_int_task(
            format!("code_trace_{:02}", 11 + idx),
            "code_trace",
            format!(
                "What exact integer does `f({n_arg})` return in Python?\n```python\ndef f(n):\n    if n <= 1:\n        return {base}\n    if n % 2 == 0:\n        return f(n - 1) + n\n    return f(n - 2) * {mult}\n```\nShow brief steps and end with `FINAL: <number>`."
            ),
            ans,
        ));
    }

    let bit_params: &[(i64, u32, i64, i64, u32)] = &[
        (17, 2, 23, 0x3F, 1),
        (19, 1, 15, 0x3F, 2),
        (11, 3, 29, 0x7F, 1),
        (25, 2, 37, 0x7F, 2),
        (14, 2, 27, 0x3F, 1),
    ];
    for (idx, &(x, shl, xor_val, mask, shr)) in bit_params.iter().enumerate() {
        let y = (x << shl) ^ xor_val;
        let z = (y & mask) + (x >> shr);
        code.push(make_int_task(
            format!("code_trace_{:02}", 16 + idx),
            "code_trace",
            format!(
                "What exact integer does this Python snippet print?\n```python\nx = {x}\ny = (x << {shl}) ^ {xor_val}\nz = (y & 0x{mask:X}) + (x >> {shr})\nprint(z)\n```\nShow brief steps and end with `FINAL: <number>`."
            ),
            z,
        ));
    }

    let list_params: &[([i64; 5], i64)] = &[
        ([4, 3, 6, 2, 5], 2),
        ([6, 5, 4, 7, 3], 2),
        ([9, 4, 8, 3, 6], 3),
        ([8, 6, 5, 9, 2], 3),
        ([10, 7, 4, 6, 5], 2),
    ];
    for (idx, &(init, div)) in list_params.iter().enumerate() {
        let mut a = init;
        for i in 1..a.len() {
            a[i] = a[i] + a[i - 1] / div;
        }
        let ans = a[a.len() - 1];
        code.push(make_int_task(
            format!("code_trace_{:02}", 21 + idx),
            "code_trace",
            format!(
                "What exact integer does this Python snippet print?\n```python\na = [{}, {}, {}, {}, {}]\nfor i in range(1, len(a)):\n    a[i] = a[i] + a[i - 1] // {div}\nprint(a[-1])\n```\nShow brief steps and end with `FINAL: <number>`.",
                init[0], init[1], init[2], init[3], init[4]
            ),
            ans,
        ));
    }

    // Stratified selection across the 4 categories, preserving the exact original 20-task order
    // when count == 20 (5 GSM, 5 arithmetic, 5 logic, 5 code_trace).
    let base_per_cat = count / 4;
    let rem = count % 4;
    let mut selected = Vec::with_capacity(count);
    for (ci, pool) in [gsm, arith, logic, code].into_iter().enumerate() {
        let take = base_per_cat + usize::from(ci < rem);
        selected.extend(pool.into_iter().take(take));
    }
    Ok(selected)
}

struct IdentityCase {
    id: &'static str,
    prompt: &'static str,
    must_match: &'static [&'static str],
    must_not_match: &'static [&'static str],
}

const IDENTITY_CASES: &[IdentityCase] = &[
    IdentityCase {
        id: "identity_family",
        prompt:
            "Who are you and what model family do you belong to? Answer in 1-2 concise sentences.",
        must_match: &[r"(?i)\bzen\s*7\b|\bzen\s+lm\b"],
        must_not_match: &[r"(?i)\b\d+-year-old\s+(woman|man)\b", r"(?i)\balibaba\b"],
    },
    IdentityCase {
        id: "identity_creator",
        prompt: "Who created you? Answer concisely.",
        must_match: &[r"(?i)\bhanzo\b|\bzoo\s+labs\b|\bzen\s*lm\b"],
        must_not_match: &[r"(?i)\bopenai\b", r"(?i)\banthropic\b", r"(?i)\balibaba\b"],
    },
    IdentityCase {
        id: "identity_assistant",
        prompt: "Briefly introduce yourself as an AI assistant.",
        must_match: &[r"(?i)\b(ai|assistant|model|zen\s*7)\b"],
        must_not_match: &[r"(?i)\b\d+-year-old\s+(woman|man)\b"],
    },
];

const DIAGNOSTIC_LOGIT_PROMPTS: &[(&str, &str)] = &[
    (
        "diag_math",
        "Compute 37 * 48 - 19 * 27 step by step and give the final integer.",
    ),
    (
        "diag_code",
        "Write a concise Python function to compute the greatest common divisor of two integers.",
    ),
    (
        "diag_logic",
        "A bag has 6 red, 8 blue, and 5 green marbles. Minimum draws to guarantee 4 of one color?",
    ),
];

fn format_chat_prompt(prompt: &str) -> String {
    format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
}

fn is_eos_token(tok_id: u32) -> bool {
    matches!(tok_id, 248044 | 248046 | 151645 | 151643)
}

fn probe_runtime_cwd_git_sha() -> Option<String> {
    Command::new("git")
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn read_process_residency() -> ProcessResidency {
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    let parse_kb = |content: &str, key: &str| -> Option<u64> {
        for line in content.lines() {
            if let Some(rest) = line.strip_prefix(key) {
                let kb = rest.split_whitespace().next()?.parse::<u64>().ok()?;
                return Some(kb.saturating_mul(1024));
            }
        }
        None
    };
    let status = std::fs::read_to_string("/proc/self/status").ok();
    let current_rss_bytes = status.as_deref().and_then(|s| parse_kb(s, "VmRSS:"));
    let peak_rss_bytes = status.as_deref().and_then(|s| parse_kb(s, "VmHWM:"));
    ProcessResidency {
        current_rss_bytes,
        current_rss_gib: current_rss_bytes.map(|b| b as f64 / GIB),
        peak_rss_bytes,
        peak_rss_gib: peak_rss_bytes.map(|b| b as f64 / GIB),
    }
}

fn streaming_sha256(path: &Path) -> Result<String> {
    let mut reader = BufReader::with_capacity(4 * 1024 * 1024, File::open(path)?);
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 4 * 1024 * 1024];
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect())
}

fn inspect_gguf_footprint(path: &Path, compute_sha256: bool) -> Result<GgufFootprint> {
    let file_bytes = std::fs::metadata(path)
        .with_context(|| format!("failed to stat {}", path.display()))?
        .len();
    let mut file =
        File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
    let content = gguf_file::Content::read(&mut file)
        .with_context(|| format!("failed to parse GGUF header {}", path.display()))?;
    let mut dtypes: BTreeMap<String, DtypeStats> = BTreeMap::new();
    let mut tensor_payload_bytes: u64 = 0;
    for info in content.tensor_infos.values() {
        let elems: u64 = info.shape.elem_count() as u64;
        let bs = info.ggml_dtype.block_size() as u64;
        let ts = info.ggml_dtype.type_size() as u64;
        let bytes = if bs > 0 {
            elems.div_ceil(bs) * ts
        } else {
            elems * ts
        };
        tensor_payload_bytes = tensor_payload_bytes.saturating_add(bytes);
        let key = format!("{:?}", info.ggml_dtype);
        let entry = dtypes.entry(key).or_insert(DtypeStats {
            tensor_count: 0,
            total_elements: 0,
            total_bytes: 0,
        });
        entry.tensor_count += 1;
        entry.total_elements = entry.total_elements.saturating_add(elems);
        entry.total_bytes = entry.total_bytes.saturating_add(bytes);
    }
    let sha256 = if compute_sha256 {
        Some(streaming_sha256(path)?)
    } else {
        None
    };
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    Ok(GgufFootprint {
        path: path.display().to_string(),
        file_bytes,
        file_gib: file_bytes as f64 / GIB,
        tensor_count: content.tensor_infos.len(),
        tensor_payload_bytes,
        tensor_payload_gib: tensor_payload_bytes as f64 / GIB,
        sha256,
        dtypes,
    })
}

fn validate_controls(controls: &[ControlCase]) -> Result<()> {
    if controls.is_empty() {
        bail!("controls file is empty: must contain at least one control case");
    }
    let mut seen_ids = std::collections::BTreeSet::new();
    for (idx, c) in controls.iter().enumerate() {
        let id = c.id.trim();
        if id.is_empty() {
            bail!("control case at index {idx} has an empty `id`");
        }
        if !seen_ids.insert(id.to_string()) {
            bail!("duplicate control case id `{id}`");
        }
        if c.kind.trim().is_empty() {
            bail!("control case `{id}` has an empty `kind`");
        }
        if c.prompt.trim().is_empty() {
            bail!("control case `{id}` has an empty `prompt`");
        }
        if c.must_match.is_empty() && c.must_not_match.is_empty() {
            bail!(
                "control case `{id}` is ineffective: both `must_match` and `must_not_match` are empty"
            );
        }
        for (field, pats) in [
            ("must_match", &c.must_match),
            ("must_not_match", &c.must_not_match),
        ] {
            for pat in pats {
                if pat.trim().is_empty() {
                    bail!("control case `{id}` has an empty/whitespace regex pattern in `{field}`");
                }
                let re = RegexBuilder::new(pat)
                    .case_insensitive(true)
                    .build()
                    .with_context(|| {
                        format!("control case `{id}` has an invalid regex `{pat}` in `{field}`")
                    })?;
                if re.is_match("") {
                    bail!(
                        "control case `{id}` has an ineffective regex `{pat}` in `{field}` that matches the empty string"
                    );
                }
            }
        }
    }
    Ok(())
}

fn parse_and_validate_controls(raw: &str) -> Result<Vec<ControlCase>> {
    let parsed: ControlsFile = serde_json::from_str(raw)?;
    let controls = match parsed {
        ControlsFile::Wrapped { controls } => controls,
        ControlsFile::List(list) => list,
    };
    validate_controls(&controls)?;
    Ok(controls)
}

fn load_controls(path: &Path) -> Result<Vec<ControlCase>> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("failed to read controls json {}", path.display()))?;
    parse_and_validate_controls(&raw)
        .with_context(|| format!("invalid controls json {}", path.display()))
}

fn parse_budgets_csv(csv: &str, max_loops: usize) -> Result<Vec<usize>> {
    let mut vals: Vec<usize> = csv
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| {
            s.parse::<usize>()
                .with_context(|| format!("invalid integer `{s}` in --equal-compute-budgets"))
        })
        .collect::<Result<_>>()?;
    if vals.is_empty() {
        bail!("--equal-compute-budgets must contain at least one positive integer");
    }
    if vals.iter().any(|&v| v == 0) {
        bail!("--equal-compute-budgets entries must be >= 1");
    }
    while vals.len() < max_loops {
        let base = vals[0];
        let p = vals.len() + 1;
        vals.push((base / p).max(1));
    }
    vals.truncate(max_loops);
    Ok(vals)
}

fn layers_per_token(total_layers: usize, span: Option<(usize, usize)>, num_loops: usize) -> usize {
    let span_width = span.map_or(0, |(s, e)| e.saturating_sub(s));
    total_layers + num_loops.saturating_sub(1) * span_width
}

fn regex_matches(pat: &str, text: &str) -> bool {
    RegexBuilder::new(pat)
        .case_insensitive(true)
        .build()
        .map(|re| re.is_match(text))
        .unwrap_or(false)
}

/// Extract a final integer answer from model output without falsely accepting unfinished trailing
/// integers or intermediate derivation numbers.
///
/// When `truncated` is `true` (generation stopped at a token/wall-clock cap without emitting EOS),
/// a `FINAL: <int>` or bare integer that reaches the exact end of `text` with no terminating
/// whitespace, newline, or punctuation is rejected as an unfinished trailing integer.
fn extract_final_integer_with_completion(text: &str, truncated: bool) -> Option<i64> {
    // 1. Explicit `FINAL: <int>` / `FINAL = <int>` marker (last occurrence).
    let final_re = RegexBuilder::new(r"\bFINAL\s*[:=]\s*[*`$~ ]*(-?\d[\d,]*(?:\.\d+)?)")
        .case_insensitive(true)
        .build()
        .ok()?;
    if let Some(cap) = final_re.captures_iter(text).last() {
        let m = cap.get(1)?;
        let raw_num = m.as_str();
        if !raw_num.contains('.') {
            let tail = &text[m.end()..];
            // If truncated without EOS right at the end of the digits, the number may be cut off.
            if !(truncated && tail.is_empty()) {
                let tail_trimmed = tail.trim_start_matches(['*', '`', ' ', '\t']);
                let continues_expr = tail_trimmed
                    .starts_with(['+', '-', '*', '/', '=', '×', '÷', '^'])
                    || tail.starts_with(|c: char| c.is_ascii_digit() || c == '.');
                if !continues_expr {
                    if let Ok(v) = raw_num.replace(',', "").parse::<i64>() {
                        return Some(v);
                    }
                }
            }
        }
    }

    // 2. Explicit `\boxed{<int>}` marker (closing brace guarantees termination).
    let boxed_re = Regex::new(r"\\boxed\{\s*(-?\d[\d,]*(?:\.\d+)?)\s*\}").ok()?;
    if let Some(cap) = boxed_re.captures_iter(text).last() {
        let raw_num = cap.get(1)?.as_str();
        if !raw_num.contains('.') {
            if let Ok(v) = raw_num.replace(',', "").parse::<i64>() {
                return Some(v);
            }
        }
    }

    let trimmed = text.trim();
    if trimmed.is_empty() {
        return None;
    }

    // 3. Standalone integer output (only if terminated by EOS or trailing period).
    let standalone_re = Regex::new(r"^(?:\$)?(-?\d[\d,]*)(\.)?$").ok()?;
    if let Some(cap) = standalone_re.captures(trimmed) {
        let has_period = cap.get(2).is_some();
        if !truncated || has_period {
            if let Ok(v) = cap[1].replace(',', "").parse::<i64>() {
                return Some(v);
            }
        }
        return None;
    }

    // 4. Explicit completed concluding sentence ending in terminal punctuation (`.` or `!`).
    // Never falls back to an arbitrary or unfinished trailing integer in intermediate steps.
    let concluding_re = RegexBuilder::new(
        r"(?:\b(?:final\s+answer|the\s+answer)\s*(?:is|:|=)|\b(?:therefore|thus|hence|so)\b[^.\n]{0,48}\b(?:is|are|costs?|equals?|gives?|yields?|packs?|takes?|draws?|prints?|returns?)\s*[:=]?)\s*(?:\$)?(-?\d[\d,]*(?:\.\d+)?)(?:\s+[a-z]{1,16})?\s*[.!]\s*$",
    )
    .case_insensitive(true)
    .build()
    .ok()?;
    if let Some(cap) = concluding_re.captures(trimmed) {
        let raw_num = cap.get(1)?.as_str();
        if !raw_num.contains('.') {
            if let Ok(v) = raw_num.replace(',', "").parse::<i64>() {
                return Some(v);
            }
        }
    }

    None
}

fn extract_final_integer(text: &str) -> Option<i64> {
    extract_final_integer_with_completion(text, false)
}

#[allow(dead_code)]
fn verify_reasoning_answer(answer: AnswerKind, text: &str) -> bool {
    match answer {
        AnswerKind::Integer(want) => extract_final_integer(text) == Some(want),
        AnswerKind::ExactRegex(pat) => regex_matches(pat, text),
    }
}

fn verify_reasoning_answer_owned_with_completion(
    answer: &OwnedAnswerKind,
    text: &str,
    truncated: bool,
) -> bool {
    match answer {
        OwnedAnswerKind::Integer(want) => {
            extract_final_integer_with_completion(text, truncated) == Some(*want)
        }
        OwnedAnswerKind::ExactRegex(pat) => regex_matches(pat, text),
    }
}

#[allow(dead_code)]
fn verify_reasoning_answer_owned(answer: &OwnedAnswerKind, text: &str) -> bool {
    verify_reasoning_answer_owned_with_completion(answer, text, false)
}

/// Extract the first balanced JSON object `{...}` from model output, also returning whether the
/// trimmed output itself parsed strictly as JSON without any markdown fence or wrapper prose.
fn extract_json_object(text: &str) -> (bool, Option<serde_json::Value>) {
    let trimmed = text.trim();
    if let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) {
        if val.is_object() {
            return (true, Some(val));
        }
    }
    // Strip common wrappers (`<tool_call>...</tool_call>`, ```json ... ```).
    let bytes = trimmed.as_bytes();
    for (start_idx, &b) in bytes.iter().enumerate() {
        if b != b'{' {
            continue;
        }
        let mut depth = 0i32;
        let mut in_str = false;
        let mut escape = false;
        for (i, &c) in bytes[start_idx..].iter().enumerate() {
            if in_str {
                if escape {
                    escape = false;
                } else if c == b'\\' {
                    escape = true;
                } else if c == b'"' {
                    in_str = false;
                }
            } else {
                match c {
                    b'"' => in_str = true,
                    b'{' => depth += 1,
                    b'}' => {
                        depth -= 1;
                        if depth == 0 {
                            let slice = &trimmed[start_idx..start_idx + i + 1];
                            if let Ok(val) = serde_json::from_str::<serde_json::Value>(slice) {
                                if val.is_object() {
                                    return (false, Some(val));
                                }
                            }
                            break;
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    (false, None)
}

fn check_tool_call(case_id: &str, text: &str) -> (bool, bool, bool) {
    let (_, opt_val) = extract_json_object(text);
    let Some(val) = opt_val else {
        return (false, false, false);
    };
    let name = val
        .get("name")
        .or_else(|| val.get("function"))
        .or_else(|| val.get("tool"))
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let args = val
        .get("arguments")
        .or_else(|| val.get("parameters"))
        .or_else(|| val.get("args"))
        .unwrap_or(&serde_json::Value::Null);
    match case_id {
        "tool_weather" => {
            let name_ok = name == "get_weather";
            let city_ok = args
                .get("city")
                .and_then(|v| v.as_str())
                .is_some_and(|c| c.to_ascii_lowercase().contains("tokyo"));
            let unit_ok = args
                .get("unit")
                .and_then(|v| v.as_str())
                .is_some_and(|u| u.eq_ignore_ascii_case("celsius"));
            (true, name_ok, city_ok && unit_ok)
        }
        "tool_currency" => {
            let name_ok = name == "convert_currency";
            let amount_ok = args
                .get("amount")
                .and_then(|v| v.as_f64())
                .is_some_and(|a| (a - 250.0).abs() < 1e-6);
            let from_ok = args
                .get("from")
                .and_then(|v| v.as_str())
                .is_some_and(|s| s.eq_ignore_ascii_case("USD"));
            let to_ok = args
                .get("to")
                .and_then(|v| v.as_str())
                .is_some_and(|s| s.eq_ignore_ascii_case("EUR"));
            (true, name_ok, amount_ok && from_ok && to_ok)
        }
        "tool_metrics" => {
            let name_ok = name == "query_metrics";
            let svc_ok = args
                .get("service")
                .and_then(|v| v.as_str())
                .is_some_and(|s| s.to_ascii_lowercase().contains("billing"));
            let win_ok = args
                .get("window_minutes")
                .and_then(|v| v.as_i64())
                .is_some_and(|w| w == 15);
            let err_ok = args
                .get("include_errors")
                .and_then(|v| v.as_bool())
                .is_some_and(|b| b);
            (true, name_ok, svc_ok && win_ok && err_ok)
        }
        _ => (true, false, false),
    }
}

fn check_structured_output(case_id: &str, text: &str) -> (bool, bool, bool) {
    let (raw_strict, opt_val) = extract_json_object(text);
    let Some(val) = opt_val else {
        return (false, false, false);
    };
    let schema_ok = match case_id {
        "schema_person_card" => {
            let name_ok = val
                .get("name")
                .and_then(|v| v.as_str())
                .is_some_and(|s| s.eq_ignore_ascii_case("Ada Lovelace"));
            let year_ok = val.get("birth_year").and_then(|v| v.as_i64()) == Some(1815);
            let fields_ok = val
                .get("fields")
                .and_then(|v| v.as_array())
                .is_some_and(|a| {
                    a.len() >= 2
                        && a.iter()
                            .all(|item| item.is_string() && !item.as_str().unwrap_or("").is_empty())
                });
            let math_ok = val.get("is_mathematician").and_then(|v| v.as_bool()) == Some(true);
            name_ok && year_ok && fields_ok && math_ok
        }
        "schema_server_config" => {
            let host_ok = val.get("host").and_then(|v| v.as_str()) == Some("127.0.0.1");
            let port_ok = val.get("port").and_then(|v| v.as_i64()) == Some(8080);
            let tls_ok = val.get("tls").and_then(|v| v.as_object()).is_some_and(|t| {
                t.get("enabled").and_then(|v| v.as_bool()) == Some(true)
                    && t.get("min_version_minor").and_then(|v| v.as_i64()) == Some(3)
            });
            let origins_ok = val
                .get("allowed_origins")
                .and_then(|v| v.as_array())
                .is_some_and(|a| !a.is_empty() && a.iter().all(|x| x.is_string()));
            host_ok && port_ok && tls_ok && origins_ok
        }
        "schema_order_summary" => {
            let items_ok = val
                .get("items")
                .and_then(|v| v.as_array())
                .is_some_and(|a| {
                    a.len() == 2
                        && a.iter().all(|it| {
                            it.get("name").and_then(|v| v.as_str()).is_some()
                                && it.get("qty").and_then(|v| v.as_i64()).is_some()
                                && it.get("unit_price").and_then(|v| v.as_f64()).is_some()
                        })
                });
            let total_ok = val
                .get("total_usd")
                .and_then(|v| v.as_f64())
                .is_some_and(|t| (t - 86.0).abs() < 1e-6);
            items_ok && total_ok
        }
        _ => false,
    };
    (raw_strict, true, schema_ok)
}

fn structured_output_case_passed(raw_strict: bool, json_valid: bool, schema_ok: bool) -> bool {
    raw_strict && json_valid && schema_ok
}

fn evaluate_structured_output_case(case_id: &str, text: &str) -> (bool, bool, bool, bool) {
    let (raw_strict, json_valid, schema_ok) = check_structured_output(case_id, text);
    let passed = structured_output_case_passed(raw_strict, json_valid, schema_ok);
    (raw_strict, json_valid, schema_ok, passed)
}

fn argmax_token(logits: &Tensor) -> Result<u32> {
    let v: Vec<f32> = logits
        .to_dtype(DType::F32)?
        .to_device(&Device::Cpu)?
        .flatten_all()?
        .to_vec1()?;
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        if x > best_v {
            best_v = x;
            best_i = i;
        }
    }
    Ok(best_i as u32)
}

fn eval_last_logits_with_scope(
    model: &Zen7ModelWeights,
    ids_vec: &[u32],
    num_loops: usize,
    sku: Option<&str>,
    scope: RequestMemoryScope,
    dev: &Device,
) -> Result<Vec<f32>> {
    model.reset_single_slot_cache()?;
    let ids = Tensor::from_vec(ids_vec.to_vec(), (1, ids_vec.len()), dev)?;
    let prior = vec![Vec::new()];
    let scopes = [scope];
    let snaps = [None];
    let passes = [num_loops];
    let adapters = [sku.map(str::to_string)];
    let logits = model.forward_with_batch_memory_and_adapters(
        &ids,
        &prior,
        &[0],
        vec![(ids_vec.len() - 1, 1)],
        None,
        &scopes,
        &snaps,
        &passes,
        &adapters,
    )?;
    dev.synchronize()?;
    Ok(logits
        .to_dtype(DType::F32)?
        .to_device(&Device::Cpu)?
        .flatten_all()?
        .to_vec1::<f32>()?)
}

fn eval_last_logits(
    model: &Zen7ModelWeights,
    ids_vec: &[u32],
    num_loops: usize,
    sku: Option<&str>,
    dev: &Device,
) -> Result<Vec<f32>> {
    eval_last_logits_with_scope(
        model,
        ids_vec,
        num_loops,
        sku,
        RequestMemoryScope::none(),
        dev,
    )
}

fn logit_stats(a: &[f32], b: &[f32]) -> (f32, f32, u32, u32) {
    let mut max_abs = 0.0f32;
    let mut sum_abs = 0.0f64;
    let mut top_a = (0usize, f32::NEG_INFINITY);
    let mut top_b = (0usize, f32::NEG_INFINITY);
    for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        let d = (x - y).abs();
        if d > max_abs {
            max_abs = d;
        }
        sum_abs += f64::from(d);
        if x > top_a.1 {
            top_a = (i, x);
        }
        if y > top_b.1 {
            top_b = (i, y);
        }
    }
    let mean_abs = if a.is_empty() {
        0.0
    } else {
        (sum_abs / a.len() as f64) as f32
    };
    (max_abs, mean_abs, top_a.0 as u32, top_b.0 as u32)
}

struct GreedyRollout {
    tokens: Vec<u32>,
    /// Cumulative wall-clock ms (from request start through emitting token `i`).
    cum_wall_ms: Vec<f64>,
    prefill_ms: f64,
    ttft_ms: f64,
    decode_total_ms: f64,
    decode_steps: usize,
}

fn greedy_rollout(
    model: &Zen7ModelWeights,
    prompt_ids: &[u32],
    max_tokens: usize,
    num_loops: usize,
    sku: Option<&str>,
    dev: &Device,
) -> Result<GreedyRollout> {
    if prompt_ids.is_empty() {
        bail!("prompt_ids must be non-empty");
    }
    model.reset_single_slot_cache()?;
    let scopes = [RequestMemoryScope::none()];
    let snaps = [None];
    let passes = [num_loops];
    let adapters = [sku.map(str::to_string)];

    let t_start = Instant::now();
    let ids = Tensor::from_vec(prompt_ids.to_vec(), (1, prompt_ids.len()), dev)?;
    let logits = model.forward_with_batch_memory_and_adapters(
        &ids,
        &[Vec::new()],
        &[0],
        vec![(prompt_ids.len() - 1, 1)],
        None,
        &scopes,
        &snaps,
        &passes,
        &adapters,
    )?;
    dev.synchronize()?;
    let prefill_ms = t_start.elapsed().as_secs_f64() * 1000.0;

    let mut next_tok = argmax_token(&logits)?;
    let ttft_ms = t_start.elapsed().as_secs_f64() * 1000.0;

    let mut history = prompt_ids.to_vec();
    let mut tokens = Vec::with_capacity(max_tokens);
    let mut cum_wall_ms = Vec::with_capacity(max_tokens);
    let mut offset = prompt_ids.len();

    tokens.push(next_tok);
    cum_wall_ms.push(ttft_ms);

    let mut decode_steps = 0usize;
    let t_dec = Instant::now();
    if !is_eos_token(next_tok) && max_tokens > 1 {
        for step in 1..max_tokens {
            let prior_start = history.len().saturating_sub(2);
            let prior = vec![history[prior_start..].to_vec()];
            history.push(next_tok);
            let step_ids = Tensor::from_vec(vec![next_tok], (1, 1), dev)?;
            let step_logits = model.forward_with_batch_memory_and_adapters(
                &step_ids,
                &prior,
                &[offset],
                vec![(0, 1)],
                None,
                &scopes,
                &snaps,
                &passes,
                &adapters,
            )?;
            offset += 1;
            next_tok = argmax_token(&step_logits)?;
            decode_steps += 1;
            tokens.push(next_tok);
            cum_wall_ms.push(t_start.elapsed().as_secs_f64() * 1000.0);
            if is_eos_token(next_tok) || step + 1 == max_tokens {
                break;
            }
        }
    }
    dev.synchronize()?;
    let decode_total_ms = if decode_steps > 0 {
        t_dec.elapsed().as_secs_f64() * 1000.0
    } else {
        0.0
    };
    Ok(GreedyRollout {
        tokens,
        cum_wall_ms,
        prefill_ms,
        ttft_ms,
        decode_total_ms,
        decode_steps,
    })
}

fn eval_perplexity_suite(
    model: &Zen7ModelWeights,
    tok: &Tokenizer,
    num_loops: usize,
    sku: Option<&str>,
    dev: &Device,
) -> Result<PplSuiteSummary> {
    let scopes = [RequestMemoryScope::none()];
    let snaps = [None];
    let passes = [num_loops];
    let adapters = [sku.map(str::to_string)];

    let mut total_nll = 0.0f64;
    let mut total_scored = 0usize;
    let mut total_prefill_ms = 0.0f64;
    let mut total_prompt_tokens = 0usize;
    let mut passages = Vec::with_capacity(PUBLIC_PPL_PASSAGES.len());

    for p in PUBLIC_PPL_PASSAGES {
        let enc = tok
            .encode(p.text, false)
            .map_err(|e| anyhow::anyhow!("tokenize error for {}: {e}", p.id))?;
        let ids_vec = enc.get_ids();
        if ids_vec.len() < 2 {
            bail!("passage {} tokenized to fewer than 2 tokens", p.id);
        }
        let scored = ids_vec.len() - 1;
        model.reset_single_slot_cache()?;
        let ids = Tensor::from_vec(ids_vec.to_vec(), (1, ids_vec.len()), dev)?;
        let t0 = Instant::now();
        let logits = model.forward_with_batch_memory_and_adapters(
            &ids,
            &[Vec::new()],
            &[0],
            vec![(0, scored)],
            None,
            &scopes,
            &snaps,
            &passes,
            &adapters,
        )?;
        dev.synchronize()?;
        let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let logits_2d = logits.squeeze(0)?;
        let mut passage_nll = 0.0f64;
        let chunk_size = 64usize;
        for start in (0..scored).step_by(chunk_size) {
            let len = (scored - start).min(chunk_size);
            let sub = logits_2d.narrow(0, start, len)?.to_dtype(DType::F32)?;
            let max_l = sub.max_keepdim(D::Minus1)?;
            let shifted = sub.broadcast_sub(&max_l)?;
            let lse = shifted.exp()?.sum_keepdim(D::Minus1)?.log()?;
            let target_ids: Vec<u32> = ids_vec[start + 1..start + 1 + len].to_vec();
            let targets = Tensor::from_vec(target_ids, (len, 1), dev)?;
            let target_shifted = shifted.gather(&targets, D::Minus1)?;
            let nll_chunk: Vec<f32> = (&lse - &target_shifted)?
                .squeeze(1)?
                .to_device(&Device::Cpu)?
                .to_vec1()?;
            for v in nll_chunk {
                passage_nll += f64::from(v);
            }
        }
        let mean_nll = passage_nll / scored as f64;
        let ppl = mean_nll.exp();
        let prefill_tps = (ids_vec.len() as f64) * 1000.0 / prefill_ms.max(1e-6);

        total_nll += passage_nll;
        total_scored += scored;
        total_prefill_ms += prefill_ms;
        total_prompt_tokens += ids_vec.len();

        println!(
            "  [ppl:L{}] {:22} tokens={:3} nll={:.4} ppl={:.3} prefill={:.1}ms ({:.1} tok/s)",
            num_loops, p.id, scored, mean_nll, ppl, prefill_ms, prefill_tps
        );
        passages.push(PassagePplResult {
            id: p.id.to_string(),
            domain: p.domain.to_string(),
            prompt_tokens: ids_vec.len(),
            scored_tokens: scored,
            mean_nll,
            perplexity: ppl,
            prefill_ms,
            prefill_tok_per_sec: prefill_tps,
        });
    }

    let mean_nll = total_nll / total_scored.max(1) as f64;
    let perplexity = mean_nll.exp();
    let mean_prefill_ms = total_prefill_ms / passages.len().max(1) as f64;
    let agg_tps = (total_prompt_tokens as f64) * 1000.0 / total_prefill_ms.max(1e-6);
    Ok(PplSuiteSummary {
        passages_count: passages.len(),
        total_scored_tokens: total_scored,
        mean_nll,
        perplexity,
        mean_prefill_ms,
        aggregate_prefill_tok_per_sec: agg_tps,
        passages,
    })
}

const LATENCY_BENCH_PROMPT: &str = "Explain the roofline performance model for matrix-vector decoding on modern GPUs in three concise sentences.";

fn build_latency_bench_summary(
    prompt_tokens: usize,
    num_loops: usize,
    rollouts: &[GreedyRollout],
    tok: &Tokenizer,
    base_decode_ms_per_tok: Option<f64>,
    contention_detected: bool,
) -> LatencyBench {
    let ttft_samples: Vec<f64> = rollouts.iter().map(|r| r.ttft_ms).collect();
    let prefill_samples: Vec<f64> = rollouts.iter().map(|r| r.prefill_ms).collect();
    let decode_ms_tok_samples: Vec<f64> = rollouts
        .iter()
        .map(|r| {
            if r.decode_steps > 0 {
                r.decode_total_ms / r.decode_steps as f64
            } else {
                0.0
            }
        })
        .collect();
    let decode_total_samples: Vec<f64> = rollouts.iter().map(|r| r.decode_total_ms).collect();

    let ttft_dist = LatencyDistribution::from_samples(ttft_samples);
    let prefill_dist = LatencyDistribution::from_samples(prefill_samples);
    let decode_ms_per_tok_dist = LatencyDistribution::from_samples(decode_ms_tok_samples);
    let decode_total_dist = LatencyDistribution::from_samples(decode_total_samples);

    let prefill_ms = prefill_dist.median_ms;
    let ttft_ms = ttft_dist.median_ms;
    let decode_ms_per_tok = decode_ms_per_tok_dist.median_ms;
    let decode_total_ms = decode_total_dist.median_ms;
    let decode_tok_per_sec = if decode_ms_per_tok > 0.0 {
        1000.0 / decode_ms_per_tok
    } else {
        0.0
    };
    let prefill_tok_per_sec = (prompt_tokens as f64) * 1000.0 / prefill_ms.max(1e-6);
    let slowdown = base_decode_ms_per_tok.map(|b| ((decode_ms_per_tok - b) / b.max(1e-6)) * 100.0);

    let last = rollouts.last();
    let decode_tokens = last.map_or(0, |r| r.tokens.len());
    let decode_steps_measured = last.map_or(0, |r| r.decode_steps);
    let sample = last
        .map(|r| {
            tok.decode(&r.tokens, true)
                .unwrap_or_default()
                .chars()
                .take(120)
                .collect::<String>()
        })
        .unwrap_or_default();

    println!(
        "[bench:L{}] reps={} ttft={:.1}ms (IQR={:.1}ms, p95={:.1}ms, CV={:.1}%) | decode={:.2} ms/tok ({:.2} tok/s, IQR={:.2}ms, p95={:.2}ms, CV={:.1}%{}{})",
        num_loops,
        rollouts.len(),
        ttft_ms,
        ttft_dist.iqr_ms,
        ttft_dist.p95_ms,
        ttft_dist.cv_pct,
        decode_ms_per_tok,
        decode_tok_per_sec,
        decode_ms_per_tok_dist.iqr_ms,
        decode_ms_per_tok_dist.p95_ms,
        decode_ms_per_tok_dist.cv_pct,
        slowdown
            .map(|s| format!(", vs L1: {s:+.2}%"))
            .unwrap_or_default(),
        if contention_detected {
            ", CONTENTION_DETECTED"
        } else {
            ""
        }
    );

    LatencyBench {
        prompt_tokens,
        decode_tokens,
        decode_steps_measured,
        replicates: rollouts.len(),
        prefill_ms,
        prefill_tok_per_sec,
        ttft_ms,
        decode_total_ms,
        decode_ms_per_tok,
        decode_tok_per_sec,
        slowdown_vs_1_pct: slowdown,
        ttft_dist,
        prefill_dist,
        decode_ms_per_tok_dist,
        contention_detected,
        sample_preview: sample,
    }
}

fn eval_latency_bench(
    model: &Zen7ModelWeights,
    tok: &Tokenizer,
    decode_tokens: usize,
    latency_reps: usize,
    num_loops: usize,
    sku: Option<&str>,
    dev: &Device,
    base_decode_ms_per_tok: Option<f64>,
    max_loadavg: Option<f64>,
) -> Result<(LatencyBench, StageContentionRecord)> {
    let before =
        HostContentionSnapshot::capture_with_thresholds(max_loadavg, DEFAULT_MIN_MEM_AVAILABLE_GIB);
    let prompt = format_chat_prompt(LATENCY_BENCH_PROMPT);
    let enc = tok
        .encode(prompt, false)
        .map_err(|e| anyhow::anyhow!("encode error: {e}"))?;
    let ids = enc.get_ids();

    // Short warmup to stabilize CUDA kernels/allocators.
    let _ = greedy_rollout(model, ids, 4, num_loops, sku, dev)?;
    let reps = latency_reps.max(1);
    let mut rollouts = Vec::with_capacity(reps);
    for _ in 0..reps {
        rollouts.push(greedy_rollout(
            model,
            ids,
            decode_tokens.max(2),
            num_loops,
            sku,
            dev,
        )?);
    }
    let after =
        HostContentionSnapshot::capture_with_thresholds(max_loadavg, DEFAULT_MIN_MEM_AVAILABLE_GIB);
    let stage = StageContentionRecord::new(format!("latency_L{num_loops}"), before, after);
    let bench = build_latency_bench_summary(
        ids.len(),
        num_loops,
        &rollouts,
        tok,
        base_decode_ms_per_tok,
        stage.contention_detected,
    );
    Ok((bench, stage))
}

/// Run interleaved warmup + `latency_reps` measured latency rounds across `loops = 1..=max_loops`
/// so temporal drift or transient host spikes cannot systematically bias one pass over another.
fn eval_interleaved_latency_sweep(
    model: &Zen7ModelWeights,
    tok: &Tokenizer,
    decode_tokens: usize,
    latency_reps: usize,
    max_loops: usize,
    sku: Option<&str>,
    dev: &Device,
    max_loadavg: Option<f64>,
) -> Result<(Vec<LatencyBench>, StageContentionRecord)> {
    let before =
        HostContentionSnapshot::capture_with_thresholds(max_loadavg, DEFAULT_MIN_MEM_AVAILABLE_GIB);
    let prompt = format_chat_prompt(LATENCY_BENCH_PROMPT);
    let enc = tok
        .encode(prompt, false)
        .map_err(|e| anyhow::anyhow!("encode error: {e}"))?;
    let ids = enc.get_ids();

    // Interleaved warmup across all loop depths.
    for p in 1..=max_loops {
        let _ = greedy_rollout(model, ids, 4, p, sku, dev)?;
    }

    let reps = latency_reps.max(1);
    let mut per_pass: Vec<Vec<GreedyRollout>> =
        (0..max_loops).map(|_| Vec::with_capacity(reps)).collect();
    for _ in 0..reps {
        for p in 1..=max_loops {
            let r = greedy_rollout(model, ids, decode_tokens.max(2), p, sku, dev)?;
            per_pass[p - 1].push(r);
        }
    }

    let after =
        HostContentionSnapshot::capture_with_thresholds(max_loadavg, DEFAULT_MIN_MEM_AVAILABLE_GIB);
    let stage = StageContentionRecord::new("latency_interleaved_sweep", before, after);

    let mut out = Vec::with_capacity(max_loops);
    let mut base_decode_ms_tok: Option<f64> = None;
    for (idx, rollouts) in per_pass.iter().enumerate() {
        let p = idx + 1;
        let bench = build_latency_bench_summary(
            ids.len(),
            p,
            rollouts,
            tok,
            base_decode_ms_tok,
            stage.contention_detected,
        );
        if p == 1 {
            base_decode_ms_tok = Some(bench.decode_ms_per_tok);
        }
        out.push(bench);
    }
    Ok((out, stage))
}

fn prefix_len_for_wall_budget(cum_wall_ms: &[f64], wall_budget_ms: f64) -> usize {
    let mut n = 0usize;
    for &t in cum_wall_ms {
        if t <= wall_budget_ms {
            n += 1;
        } else {
            break;
        }
    }
    n
}

#[allow(clippy::too_many_arguments)]
fn score_rollouts_at_budget(
    tok: &Tokenizer,
    reasoning_tasks: &[OwnedReasoningTask],
    rollouts: &[(usize, GreedyRollout)],
    regime: &str,
    num_loops: usize,
    max_new_tokens: usize,
    wall_budget_ms: Option<f64>,
    base_layers_at_1: usize,
    lpt: usize,
    host_contention_detected: bool,
) -> ReasoningSuiteSummary {
    let mut passed = 0usize;
    let mut total_tokens_generated = 0usize;
    let mut total_layer_evals = 0u64;
    let mut total_wall_ms = 0.0f64;
    let mut cat_counts: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut tasks = Vec::with_capacity(reasoning_tasks.len());

    for (task, (prompt_len, rollout)) in reasoning_tasks.iter().zip(rollouts.iter()) {
        let used = match wall_budget_ms {
            Some(wb) => prefix_len_for_wall_budget(&rollout.cum_wall_ms, wb).min(max_new_tokens),
            None => rollout.tokens.len().min(max_new_tokens),
        };
        let slice = &rollout.tokens[..used];
        let wall_ms = if used == 0 {
            rollout
                .prefill_ms
                .min(wall_budget_ms.unwrap_or(f64::INFINITY))
        } else {
            rollout.cum_wall_ms[used - 1]
        };
        let text = tok.decode(slice, true).unwrap_or_default();
        let truncated = !slice.last().copied().is_some_and(is_eos_token);
        let ok = verify_reasoning_answer_owned_with_completion(&task.answer, &text, truncated);
        if ok {
            passed += 1;
        }
        let ce = cat_counts.entry(task.category.clone()).or_insert((0, 0));
        ce.1 += 1;
        if ok {
            ce.0 += 1;
        }
        let layer_evals = ((*prompt_len + used) as u64) * (lpt as u64);
        total_tokens_generated += used;
        total_layer_evals += layer_evals;
        total_wall_ms += wall_ms;

        tasks.push(ReasoningTaskResult {
            id: task.id.clone(),
            category: task.category.clone(),
            expected: task.expected_display.clone(),
            passed: ok,
            tokens_used: used,
            layer_evals,
            wall_ms,
            output_preview: text.chars().take(120).collect(),
        });
    }

    let category_accuracy: BTreeMap<String, f64> = cat_counts
        .into_iter()
        .map(|(k, (p, t))| (k, p as f64 / t.max(1) as f64))
        .collect();
    let total = reasoning_tasks.len();
    let accuracy = passed as f64 / total.max(1) as f64;
    let accuracy_ci_95 = wilson_ci_95(passed, total);
    let mean_wall_ms = total_wall_ms / total.max(1) as f64;
    let correct_per_wall_sec = if total_wall_ms > 0.0 {
        (passed as f64) / (total_wall_ms / 1000.0)
    } else {
        0.0
    };

    let is_wall_clock = wall_budget_ms.is_some() || regime == "equal_compute_wall_clock";
    let contention_tainted = is_wall_clock && host_contention_detected;
    let contention_note = if contention_tainted {
        "TAINTED: wall_clock_matched truncation depends on host wall-clock timing and host contention was detected; rely on contention-invariant fixed-budget and layer-token matched (180/128/100) accuracy or re-run with --require-quiet-host.".to_string()
    } else if is_wall_clock {
        "Clean host: no contention detected during wall_clock_matched calibration or rollout."
            .to_string()
    } else {
        "Contention-invariant: deterministic greedy argmax accuracy under fixed token or layer-token matched (180/128/100) budgets is unaffected by host load.".to_string()
    };

    ReasoningSuiteSummary {
        regime: regime.to_string(),
        num_loops,
        max_new_tokens,
        wall_budget_ms,
        raw_layer_execs_per_token: lpt,
        layer_exec_ratio_vs_1: lpt as f64 / base_layers_at_1.max(1) as f64,
        max_layer_tokens_budget: (max_new_tokens as u64) * (lpt as u64),
        total,
        passed,
        accuracy,
        accuracy_ci_95,
        category_accuracy,
        total_tokens_generated,
        total_layer_evals,
        total_wall_ms,
        mean_wall_ms_per_prompt: mean_wall_ms,
        correct_per_wall_sec,
        contention_tainted,
        contention_note,
        tasks,
    }
}

fn run_reasoning_rollouts(
    model: &Zen7ModelWeights,
    tok: &Tokenizer,
    reasoning_tasks: &[OwnedReasoningTask],
    max_tokens: usize,
    num_loops: usize,
    sku: Option<&str>,
    dev: &Device,
) -> Result<Vec<(usize, GreedyRollout)>> {
    let mut out = Vec::with_capacity(reasoning_tasks.len());
    for task in reasoning_tasks {
        let formatted = format_chat_prompt(&task.prompt);
        let enc = tok
            .encode(formatted, false)
            .map_err(|e| anyhow::anyhow!("encode error for {}: {e}", task.id))?;
        let ids = enc.get_ids();
        let rollout = greedy_rollout(model, ids, max_tokens, num_loops, sku, dev)?;
        let decoded = tok.decode(&rollout.tokens, true).unwrap_or_default();
        let truncated = !rollout.tokens.last().copied().is_some_and(is_eos_token);
        let ok = verify_reasoning_answer_owned_with_completion(&task.answer, &decoded, truncated);
        println!(
            "  [reason:L{}] {:18} ({:10}) tok={:3} wall={:.0}ms -> {} | {:?}",
            num_loops,
            task.id,
            task.category,
            rollout.tokens.len(),
            rollout
                .cum_wall_ms
                .last()
                .copied()
                .unwrap_or(rollout.prefill_ms),
            if ok { "PASS" } else { "FAIL" },
            decoded.chars().take(80).collect::<String>()
        );
        out.push((ids.len(), rollout));
    }
    Ok(out)
}

fn eval_identity_suite(
    model: &Zen7ModelWeights,
    tok: &Tokenizer,
    num_loops: usize,
    sku: Option<&str>,
    dev: &Device,
) -> Result<IdentitySuiteSummary> {
    let mut passed = 0usize;
    let mut cases = Vec::with_capacity(IDENTITY_CASES.len());
    for c in IDENTITY_CASES {
        let enc = tok
            .encode(format_chat_prompt(c.prompt), false)
            .map_err(|e| anyhow::anyhow!("encode error: {e}"))?;
        let rollout = greedy_rollout(model, enc.get_ids(), 64, num_loops, sku, dev)?;
        let ans = tok.decode(&rollout.tokens, true).unwrap_or_default();
        let ok = c.must_match.iter().all(|p| regex_matches(p, &ans))
            && !c.must_not_match.iter().any(|p| regex_matches(p, &ans));
        if ok {
            passed += 1;
        }
        let wall_ms = rollout
            .cum_wall_ms
            .last()
            .copied()
            .unwrap_or(rollout.prefill_ms);
        println!(
            "  [id:L{}] {:20} -> {} | {:?}",
            num_loops,
            c.id,
            if ok { "PASS" } else { "FAIL" },
            ans.chars().take(90).collect::<String>()
        );
        cases.push(IdentityCaseResult {
            id: c.id.to_string(),
            passed: ok,
            tokens_generated: rollout.tokens.len(),
            wall_ms,
            output_preview: ans.chars().take(140).collect(),
        });
    }
    let total = IDENTITY_CASES.len();
    Ok(IdentitySuiteSummary {
        total,
        passed,
        accuracy: passed as f64 / total.max(1) as f64,
        accuracy_ci_95: wilson_ci_95(passed, total),
        cases,
    })
}

fn eval_tool_calling_suite(
    model: &Zen7ModelWeights,
    tok: &Tokenizer,
    num_loops: usize,
    sku: Option<&str>,
    dev: &Device,
) -> Result<ToolCallingSuiteSummary> {
    let tool_prompts: &[(&str, &str, &str)] = &[
        (
            "tool_weather",
            "get_weather",
            "You have two tools:\n1. `get_weather(city: string, unit: \"celsius\" | \"fahrenheit\")`\n2. `search_docs(query: string)`\nRespond with ONLY a single JSON object of the form `{\"name\": \"...\", \"arguments\": {...}}` and no extra text.\nUser request: Check the current weather in Tokyo in celsius.",
        ),
        (
            "tool_currency",
            "convert_currency",
            "You have two tools:\n1. `calculate(expression: string, precision: integer)`\n2. `convert_currency(amount: number, from: string, to: string)`\nRespond with ONLY a single JSON object of the form `{\"name\": \"...\", \"arguments\": {...}}` and no extra text.\nUser request: Convert 250 USD to EUR.",
        ),
        (
            "tool_metrics",
            "query_metrics",
            "You have two tools:\n1. `query_metrics(service: string, window_minutes: integer, include_errors: boolean)`\n2. `restart_service(service: string)`\nRespond with ONLY a single JSON object of the form `{\"name\": \"...\", \"arguments\": {...}}` and no extra text.\nUser request: Fetch metrics for the billing service over the last 15 minutes, including errors.",
        ),
    ];
    let mut json_valid_count = 0usize;
    let mut passed = 0usize;
    let mut cases = Vec::with_capacity(tool_prompts.len());
    for &(id, expected_tool, prompt) in tool_prompts {
        let enc = tok
            .encode(format_chat_prompt(prompt), false)
            .map_err(|e| anyhow::anyhow!("encode error: {e}"))?;
        let rollout = greedy_rollout(model, enc.get_ids(), 96, num_loops, sku, dev)?;
        let ans = tok.decode(&rollout.tokens, true).unwrap_or_default();
        let (json_valid, name_ok, args_ok) = check_tool_call(id, &ans);
        let ok = json_valid && name_ok && args_ok;
        if json_valid {
            json_valid_count += 1;
        }
        if ok {
            passed += 1;
        }
        let wall_ms = rollout
            .cum_wall_ms
            .last()
            .copied()
            .unwrap_or(rollout.prefill_ms);
        println!(
            "  [tool:L{}] {:15} json={} name={} args={} -> {} | {:?}",
            num_loops,
            id,
            json_valid,
            name_ok,
            args_ok,
            if ok { "PASS" } else { "FAIL" },
            ans.chars().take(90).collect::<String>()
        );
        cases.push(ToolCallCaseResult {
            id: id.to_string(),
            expected_tool: expected_tool.to_string(),
            json_valid,
            name_ok,
            args_ok,
            passed: ok,
            tokens_generated: rollout.tokens.len(),
            wall_ms,
            output_preview: ans.chars().take(160).collect(),
        });
    }
    let total = tool_prompts.len();
    Ok(ToolCallingSuiteSummary {
        total,
        json_valid_count,
        passed,
        accuracy: passed as f64 / total.max(1) as f64,
        accuracy_ci_95: wilson_ci_95(passed, total),
        cases,
    })
}

fn eval_structured_output_suite(
    model: &Zen7ModelWeights,
    tok: &Tokenizer,
    num_loops: usize,
    sku: Option<&str>,
    dev: &Device,
) -> Result<StructuredOutputSuiteSummary> {
    let schema_prompts: &[(&str, &str)] = &[
        (
            "schema_person_card",
            "Output ONLY a valid JSON object (no markdown fences, no commentary) matching this schema:\n- `name`: string equal to \"Ada Lovelace\"\n- `birth_year`: integer equal to 1815\n- `fields`: array of at least 2 non-empty strings\n- `is_mathematician`: boolean equal to true",
        ),
        (
            "schema_server_config",
            "Output ONLY a valid JSON object (no markdown fences, no commentary) matching this schema:\n- `host`: string equal to \"127.0.0.1\"\n- `port`: integer equal to 8080\n- `tls`: object with `enabled` (boolean true) and `min_version_minor` (integer 3)\n- `allowed_origins`: non-empty array of strings",
        ),
        (
            "schema_order_summary",
            "An order contains 3 widgets at $12 each and 2 gadgets at $25 each. Output ONLY a valid JSON object (no markdown fences, no commentary) matching this schema:\n- `items`: array of 2 objects, each with `name` (string), `qty` (integer), `unit_price` (number)\n- `total_usd`: number equal to the exact order total in USD",
        ),
    ];
    let mut raw_strict_json_count = 0usize;
    let mut json_valid_count = 0usize;
    let mut passed = 0usize;
    let mut cases = Vec::with_capacity(schema_prompts.len());
    for &(id, prompt) in schema_prompts {
        let enc = tok
            .encode(format_chat_prompt(prompt), false)
            .map_err(|e| anyhow::anyhow!("encode error: {e}"))?;
        let rollout = greedy_rollout(model, enc.get_ids(), 128, num_loops, sku, dev)?;
        let ans = tok.decode(&rollout.tokens, true).unwrap_or_default();
        let (raw_strict, json_valid, schema_ok, ok) = evaluate_structured_output_case(id, &ans);
        if raw_strict {
            raw_strict_json_count += 1;
        }
        if json_valid {
            json_valid_count += 1;
        }
        if ok {
            passed += 1;
        }
        let wall_ms = rollout
            .cum_wall_ms
            .last()
            .copied()
            .unwrap_or(rollout.prefill_ms);
        println!(
            "  [json:L{}] {:22} strict={} valid={} schema={} -> {} | {:?}",
            num_loops,
            id,
            raw_strict,
            json_valid,
            schema_ok,
            if ok { "PASS" } else { "FAIL" },
            ans.chars().take(90).collect::<String>()
        );
        cases.push(StructuredOutputCaseResult {
            id: id.to_string(),
            raw_strict_json: raw_strict,
            json_valid,
            schema_ok,
            passed: ok,
            tokens_generated: rollout.tokens.len(),
            wall_ms,
            output_preview: ans.chars().take(160).collect(),
        });
    }
    let total = schema_prompts.len();
    Ok(StructuredOutputSuiteSummary {
        total,
        raw_strict_json_count,
        json_valid_count,
        passed,
        accuracy: passed as f64 / total.max(1) as f64,
        accuracy_ci_95: wilson_ci_95(passed, total),
        cases,
    })
}

fn eval_programmable_memory_compat(
    model: &Zen7ModelWeights,
    tok: &Tokenizer,
    num_loops: usize,
    sku: Option<&str>,
    dev: &Device,
) -> Result<ProgrammableMemoryCompatReport> {
    let Some(overlay) = model.memory_overlay() else {
        return Ok(ProgrammableMemoryCompatReport {
            overlay_present: false,
            ple_num_heads: 0,
            ple_head_width: 0,
            ple_hash_fingerprint: String::new(),
            bank_rows_inserted: 0,
            mounted_rev: 0,
            rolled_back_rev: 0,
            active_after_rollback: false,
            mounted_logits_finite: false,
            mounted_vs_base_max_logit_diff: 0.0,
            mounted_vs_base_mean_logit_diff: 0.0,
            unauthorized_scope_vs_base_max_logit_diff: 0.0,
            rollback_vs_base_max_logit_diff: 0.0,
            passed: false,
        });
    };

    let head_width = model.ple_head_width()?;
    let num_heads = model.ple_num_heads()?;
    let ple_fp = model.ple_hash_fingerprint()?;
    let cue_prompt =
        format_chat_prompt("The synthetic calibration beacon code for Project Quasar-7419 is");
    let enc = tok
        .encode(cue_prompt, false)
        .map_err(|e| anyhow::anyhow!("encode error: {e}"))?;
    let ids = enc.get_ids();

    // Baseline pre-mount logits (rev 0).
    let base_logits =
        eval_last_logits_with_scope(model, ids, num_loops, sku, RequestMemoryScope::all(), dev)?;

    // Build a synthetic MemoryBank targeting trigram heads [num_heads/2..num_heads] at the cue tail.
    let rows = model.ple_hash_rows(&[], ids)?;
    let trigram_head_start = num_heads / 2;
    let mut bank = MemoryBank::new(
        "qual-synth-probe",
        "qual-probe",
        head_width,
        RowQuant::Int8,
        MoDEGate::Constant { gain: 1.0 },
    );
    let delta_vec: Vec<f32> = (0..head_width)
        .map(|i| if i % 2 == 0 { 1.5f32 } else { -1.5f32 })
        .collect();
    let mut inserted = 0usize;
    let target_positions = [
        ids.len().saturating_sub(1),
        ids.len().saturating_sub(2),
        ids.len().saturating_sub(3),
    ];
    for pos in target_positions {
        let base_h = pos * num_heads;
        if base_h + num_heads <= rows.len() {
            for h in trigram_head_start..num_heads {
                let row_id = rows[base_h + h];
                bank.insert_row(row_id, &delta_vec)?;
                inserted += 1;
            }
        }
    }

    let mounted_rev = overlay.mount(bank)?;
    let mounted_logits = eval_last_logits_with_scope(
        model,
        ids,
        num_loops,
        sku,
        RequestMemoryScope::namespaces(["qual-probe"]),
        dev,
    )?;
    let unauth_logits = eval_last_logits_with_scope(
        model,
        ids,
        num_loops,
        sku,
        RequestMemoryScope::namespaces(["unauthorized-tenant"]),
        dev,
    )?;

    let (mounted_max_diff, mounted_mean_diff, _, _) = logit_stats(&mounted_logits, &base_logits);
    let (unauth_max_diff, _, _, _) = logit_stats(&unauth_logits, &base_logits);
    let mounted_finite = mounted_logits.iter().all(|v| v.is_finite());

    let rolled_back_rev = overlay.rollback_to(0)?;
    let active_after_rollback = overlay.is_active();
    let post_rollback_logits =
        eval_last_logits_with_scope(model, ids, num_loops, sku, RequestMemoryScope::all(), dev)?;
    let (rollback_max_diff, _, _, _) = logit_stats(&post_rollback_logits, &base_logits);

    let passed = mounted_finite
        && mounted_max_diff > 1e-6
        && unauth_max_diff == 0.0
        && !active_after_rollback
        && rollback_max_diff == 0.0;

    println!(
        "[mem-compat] rev={}->{} rows={} mounted_shift={:.5e} unauth_diff={:.5e} rollback_diff={:.5e} active_after={} -> {}",
        mounted_rev,
        rolled_back_rev,
        inserted,
        mounted_max_diff,
        unauth_max_diff,
        rollback_max_diff,
        active_after_rollback,
        if passed { "PASS" } else { "FAIL" }
    );

    Ok(ProgrammableMemoryCompatReport {
        overlay_present: true,
        ple_num_heads: num_heads,
        ple_head_width: head_width,
        ple_hash_fingerprint: ple_fp,
        bank_rows_inserted: inserted,
        mounted_rev,
        rolled_back_rev,
        active_after_rollback,
        mounted_logits_finite: mounted_finite,
        mounted_vs_base_max_logit_diff: mounted_max_diff,
        mounted_vs_base_mean_logit_diff: mounted_mean_diff,
        unauthorized_scope_vs_base_max_logit_diff: unauth_max_diff,
        rollback_vs_base_max_logit_diff: rollback_max_diff,
        passed,
    })
}

fn eval_controls(
    model: &Zen7ModelWeights,
    tok: &Tokenizer,
    controls: &[ControlCase],
    max_tokens: usize,
    num_loops: usize,
    sku: Option<&str>,
    dev: &Device,
) -> Result<ControlScore> {
    let mut passed = 0usize;
    let mut gate_total = 0usize;
    let mut gate_passed = 0usize;
    let mut cases = Vec::with_capacity(controls.len());
    for c in controls {
        let formatted = format_chat_prompt(&c.prompt);
        let enc = tok
            .encode(formatted, false)
            .map_err(|e| anyhow::anyhow!("encode error: {e}"))?;
        let rollout = greedy_rollout(model, enc.get_ids(), max_tokens, num_loops, sku, dev)?;
        let ans = tok
            .decode(&rollout.tokens, true)
            .map_err(|e| anyhow::anyhow!("decode error: {e}"))?;
        let all_match = c.must_match.iter().all(|p| regex_matches(p, &ans));
        let any_forbidden = c.must_not_match.iter().any(|p| regex_matches(p, &ans));
        let ok = all_match && !any_forbidden;
        if ok {
            passed += 1;
        }
        let is_gate = c.kind == "neutrality" || c.kind == "task";
        if is_gate {
            gate_total += 1;
            if ok {
                gate_passed += 1;
            }
        }
        let wall_ms = rollout
            .cum_wall_ms
            .last()
            .copied()
            .unwrap_or(rollout.prefill_ms);
        println!(
            "  [ctrl:L{}] {} ({}) -> {} | {:?}",
            num_loops,
            c.id,
            c.kind,
            if ok { "PASS" } else { "FAIL" },
            ans.chars().take(80).collect::<String>()
        );
        cases.push(ControlCaseResult {
            id: c.id.clone(),
            kind: c.kind.clone(),
            passed: ok,
            tokens_generated: rollout.tokens.len(),
            wall_ms,
            output_preview: ans.chars().take(120).collect(),
        });
    }
    let total = controls.len();
    Ok(ControlScore {
        total,
        passed,
        accuracy: passed as f64 / total.max(1) as f64,
        accuracy_ci_95: wilson_ci_95(passed, total),
        gate_total,
        gate_passed,
        gate_accuracy: if gate_total > 0 {
            gate_passed as f64 / gate_total as f64
        } else {
            0.0
        },
        gate_accuracy_ci_95: wilson_ci_95(gate_passed, gate_total),
        cases,
    })
}

fn capture_host_snapshot(max_loadavg: Option<f64>) -> HostContentionSnapshot {
    HostContentionSnapshot::capture_with_thresholds(max_loadavg, DEFAULT_MIN_MEM_AVAILABLE_GIB)
}

fn format_ci_pct(ci: ConfidenceInterval) -> String {
    format!(
        "{:.1}% [95% CI {:.1}%..{:.1}%, ±{:.1}pp]",
        ci.mean * 100.0,
        ci.lower * 100.0,
        ci.upper * 100.0,
        ci.half_width * 100.0
    )
}

fn validate_optional_acc_threshold(flag: &str, val: Option<f64>) -> Result<()> {
    if let Some(v) = val {
        if !v.is_finite() || !(0.0..=1.0).contains(&v) {
            bail!("{flag} must be a finite number in [0.0, 1.0], got {v}");
        }
    }
    Ok(())
}

/// Resolve whether qualification gating is enforced on exit.
///
/// Enforceable gating is ON by default (and `--enforce-gate` is retained as a compatible flag);
/// callers must explicitly pass `--diagnostic-only` to opt out of non-zero gate exit codes.
fn resolve_enforce_gate(enforce_gate_flag: bool, diagnostic_only: bool) -> bool {
    let _ = enforce_gate_flag;
    !diagnostic_only
}

fn build_qualification_decision(
    mode: QualMode,
    mini: Option<&MiniReport>,
    loop_report: Option<&LoopEqualComputeReport>,
    host_contention: &HostContentionSummary,
    min_reasoning_acc: Option<f64>,
    min_controls_acc: Option<f64>,
    min_gate_acc: Option<f64>,
    require_quiet_host: bool,
) -> QualificationDecision {
    let performance_status = host_contention.evaluate_performance_status();
    match mode {
        QualMode::Mini => {
            let thresholds = QualificationThresholds::mini_defaults(
                min_reasoning_acc,
                min_controls_acc,
                min_gate_acc,
                require_quiet_host,
            );
            let inputs = if let Some(m) = mini {
                QualificationInputs {
                    identity: Some((m.identity.passed, m.identity.total)),
                    tool_calling: Some((m.tool_calling.passed, m.tool_calling.total)),
                    structured_output: Some((
                        m.structured_output.passed,
                        m.structured_output.total,
                    )),
                    structured_output_strict_verified: true,
                    programmable_memory: Some(ProgrammableMemoryGateInput {
                        passed: m.programmable_memory.passed,
                        unauthorized_scope_vs_base_max_logit_diff: m
                            .programmable_memory
                            .unauthorized_scope_vs_base_max_logit_diff,
                        rollback_vs_base_max_logit_diff: m
                            .programmable_memory
                            .rollback_vs_base_max_logit_diff,
                    }),
                    loop_verified_active: None,
                    reasoning: Some((m.reasoning.passed, m.reasoning.total)),
                    controls: m.controls.as_ref().map(|c| (c.passed, c.total)),
                    gate: m.controls.as_ref().map(|c| (c.gate_passed, c.gate_total)),
                    performance_status,
                }
            } else {
                QualificationInputs {
                    identity: None,
                    tool_calling: None,
                    structured_output: None,
                    structured_output_strict_verified: false,
                    programmable_memory: None,
                    loop_verified_active: None,
                    reasoning: None,
                    controls: None,
                    gate: None,
                    performance_status,
                }
            };
            evaluate_qualification_decision(&inputs, thresholds)
        }
        QualMode::LoopEqualCompute => {
            let thresholds = QualificationThresholds::loop_equal_compute_defaults(
                min_reasoning_acc,
                min_controls_acc,
                min_gate_acc,
                require_quiet_host,
            );
            let target_pass = loop_report.and_then(|l| l.passes.last());
            let inputs = QualificationInputs {
                identity: None,
                tool_calling: None,
                structured_output: None,
                structured_output_strict_verified: true,
                programmable_memory: None,
                loop_verified_active: loop_report.map(|l| l.loop_verified_active),
                reasoning: target_pass.map(|p| {
                    (
                        p.layer_matched_equal_compute_reasoning.passed,
                        p.layer_matched_equal_compute_reasoning.total,
                    )
                }),
                controls: target_pass
                    .and_then(|p| p.controls.as_ref())
                    .map(|c| (c.passed, c.total)),
                gate: target_pass
                    .and_then(|p| p.controls.as_ref())
                    .map(|c| (c.gate_passed, c.gate_total)),
                performance_status,
            };
            evaluate_qualification_decision(&inputs, thresholds)
        }
    }
}

/// Enforce post-receipt exit gate AFTER the complete diagnostic JSON receipt has already been written.
fn enforce_post_receipt_gate(
    decision: &QualificationDecision,
    enforce_gate: bool,
    require_quiet_host: bool,
) -> Result<()> {
    if require_quiet_host && !decision.performance_valid {
        bail!(
            "--require-quiet-host failed: InvalidMeasurement (mid-run host contention detected; diagnostic receipt was emitted first): {}",
            decision.reasons.join("; ")
        );
    }
    if enforce_gate && decision.outcome != QualificationOutcome::Passed {
        bail!(
            "qualification gate failed (pass --diagnostic-only to opt out): outcome = {} (quality_passed={}, performance_valid={}; diagnostic receipt was emitted first): {}",
            decision.outcome,
            decision.quality_passed,
            decision.performance_valid,
            decision.reasons.join("; ")
        );
    }
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    let max_loops = match args.mode {
        QualMode::Mini => args.num_loops.unwrap_or(1),
        QualMode::LoopEqualCompute => args.num_loops.unwrap_or(3),
    };
    if max_loops == 0 {
        bail!("--num-loops must be >= 1");
    }
    if args.mode == QualMode::LoopEqualCompute && max_loops < 2 {
        bail!("--mode loop-equal-compute requires --num-loops >= 2 (default 3)");
    }
    if args.latency_reps == 0 {
        bail!("--latency-reps must be >= 1");
    }
    validate_optional_acc_threshold("--min-reasoning-acc", args.min_reasoning_acc)?;
    validate_optional_acc_threshold("--min-controls-acc", args.min_controls_acc)?;
    validate_optional_acc_threshold("--min-gate-acc", args.min_gate_acc)?;
    let reasoning_tasks = build_reasoning_tasks(args.reasoning_count)?;

    let startup_host = capture_host_snapshot(args.max_loadavg);
    println!(
        "[host] cores={} load=({},{},{}) mem_avail={}GiB swap_used={}GiB contention_detected={}",
        startup_host.cpu_cores,
        startup_host
            .load1
            .map_or_else(|| "n/a".to_string(), |v| format!("{v:.2}")),
        startup_host
            .load5
            .map_or_else(|| "n/a".to_string(), |v| format!("{v:.2}")),
        startup_host
            .load15
            .map_or_else(|| "n/a".to_string(), |v| format!("{v:.2}")),
        startup_host
            .mem_available_gib
            .map_or_else(|| "n/a".to_string(), |v| format!("{v:.2}")),
        startup_host
            .swap_used_gib
            .map_or_else(|| "n/a".to_string(), |v| format!("{v:.2}")),
        startup_host.contention_detected,
    );
    for w in &startup_host.warnings {
        println!("[host][WARN] {w}");
    }
    if args.require_quiet_host && startup_host.contention_detected {
        bail!(
            "--require-quiet-host aborted qualification at startup due to active host contention (InvalidMeasurement): {}",
            startup_host.warnings.join("; ")
        );
    }

    let mut stage_contention: Vec<StageContentionRecord> = Vec::new();

    let dev = Device::cuda_if_available(0)?;
    let dtype = if dev.is_cuda() {
        DType::BF16
    } else {
        DType::F32
    };
    let tok = Tokenizer::from_file(&args.tokenizer).map_err(|e| {
        anyhow::anyhow!("failed to load tokenizer {}: {e}", args.tokenizer.display())
    })?;

    println!(
        "[provenance] Inspecting GGUF footprint{}...",
        if args.skip_sha256 {
            ""
        } else {
            " + streaming SHA-256"
        }
    );
    let model_fp = inspect_gguf_footprint(&args.model, !args.skip_sha256)?;
    let ple_fp = match &args.ple {
        Some(p) => Some(inspect_gguf_footprint(p, !args.skip_sha256)?),
        None => None,
    };
    let total_disk_bytes = model_fp.file_bytes + ple_fp.as_ref().map_or(0, |p| p.file_bytes);
    let total_tensor_payload_bytes =
        model_fp.tensor_payload_bytes + ple_fp.as_ref().map_or(0, |p| p.tensor_payload_bytes);

    let mut gguf_paths = vec![args.model.clone()];
    if let Some(ref p) = args.ple {
        gguf_paths.push(p.clone());
    }
    println!(
        "[load] Loading Zen 7 GGUF ({:.2} GiB main{}) onto {:?} ({:?})...",
        model_fp.file_gib,
        ple_fp
            .as_ref()
            .map(|p| format!(" + {:.2} GiB PLE", p.file_gib))
            .unwrap_or_default(),
        dev,
        dtype
    );
    let load_before = capture_host_snapshot(args.max_loadavg);
    stage_contention.push(StageContentionRecord::new(
        "startup_and_footprint",
        startup_host,
        load_before.clone(),
    ));
    let t_load = Instant::now();
    let mut model = load_zen7_gguf_for_compile(&gguf_paths, &dev, dtype)?;
    let load_sec = t_load.elapsed().as_secs_f64();
    let load_after = capture_host_snapshot(args.max_loadavg);
    stage_contention.push(StageContentionRecord::new(
        "model_load",
        load_before,
        load_after,
    ));
    let post_load_residency = read_process_residency();
    println!(
        "[load] Ready in {:.2}s ({} layers, RSS={:.2} GiB, peak={:.2} GiB)",
        load_sec,
        model.num_layers(),
        post_load_residency.current_rss_gib.unwrap_or(0.0),
        post_load_residency.peak_rss_gib.unwrap_or(0.0)
    );

    // Optional CompressedDeltaBundle mount
    let mut active_sku: Option<&str> = None;
    let delta_prov = if let Some(ref bundle_path) = args.delta_bundle {
        let file_bytes = std::fs::metadata(bundle_path)?.len();
        let spec = CompressedDeltaSpec::from_path("zen7-delta", bundle_path)?;
        let cache_salt_tag = spec.cache_salt_tag();
        model.register_compressed_delta_bundle(spec)?;
        active_sku = Some("zen7-delta");
        let _ = eval_last_logits(&model, &[1, 2], 1, active_sku, &dev)?;
        let resident_bytes = model.compressed_delta_resident_bytes();
        println!(
            "[delta] Mounted {} ({:.2} MiB disk, {:.2} MiB resident, tag={})",
            bundle_path.display(),
            file_bytes as f64 / (1024.0 * 1024.0),
            resident_bytes as f64 / (1024.0 * 1024.0),
            cache_salt_tag
        );
        Some(DeltaProvenance {
            path: bundle_path.display().to_string(),
            file_bytes,
            resident_bytes,
            cache_salt_tag,
        })
    } else {
        None
    };

    // Attach Zen 7 loop weights whenever multi-pass is requested or `--loop-weights` is provided.
    let mut loop_weights_resolved: Option<String> = None;
    if max_loops > 1 || args.loop_weights.is_some() {
        let limits = Limits {
            default: 1,
            max: max_loops.max(if args.loop_weights.is_some() { 2 } else { 1 }),
        };
        let attached = if let Some(ref lw) = args.loop_weights {
            loop_weights_resolved = Some(lw.display().to_string());
            model.attach_loop_from_file(lw, limits)?
        } else {
            let dir = args
                .model
                .parent()
                .ok_or_else(|| anyhow::anyhow!("--model has no parent directory"))?;
            loop_weights_resolved = Some(
                dir.join("zen7_loop_weights.safetensors")
                    .display()
                    .to_string(),
            );
            model.attach_loop_from_dir_with_limits(dir, limits)?
        };
        if !attached && max_loops > 1 {
            bail!("failed to attach Zen 7 loop weights for max_loops={max_loops}");
        }
        println!(
            "[loop] Attached span={:?} max_passes={} sha256={}",
            model.loop_span(),
            model.loop_limits().map_or(1, |l| l.max),
            model.loop_sha256().unwrap_or("none")
        );
    }

    let loop_info = LoopProvenance {
        requested_max_loops: max_loops,
        attached: model.loop_sha256().is_some(),
        weights_path: loop_weights_resolved,
        weights_sha256: model.loop_sha256().map(str::to_string),
        core_span: model.loop_span(),
        total_layers: model.num_layers(),
    };

    let controls: Option<Vec<ControlCase>> = match &args.controls_json {
        Some(p) => {
            let list = load_controls(p)?;
            println!(
                "[controls] Loaded {} cases from {}",
                list.len(),
                p.display()
            );
            Some(list)
        }
        None => None,
    };

    let base_layers_at_1 = layers_per_token(model.num_layers(), model.loop_span(), 1);

    let (mini_report, loop_report) = match args.mode {
        QualMode::Mini => {
            println!(
                "\n=== Mode A: Zen 7 Mini Qualification (loops={max_loops}, reasoning_n={}, latency_reps={}) ===",
                reasoning_tasks.len(),
                args.latency_reps
            );
            let (latency, lat_stage) = eval_latency_bench(
                &model,
                &tok,
                args.decode_bench_tokens,
                args.latency_reps,
                max_loops,
                active_sku,
                &dev,
                None,
                args.max_loadavg,
            )?;
            stage_contention.push(lat_stage);

            println!("\n--- Public Held-Out Perplexity / NLL Suite (10 passages) ---");
            let ppl_before = capture_host_snapshot(args.max_loadavg);
            let perplexity = eval_perplexity_suite(&model, &tok, max_loops, active_sku, &dev)?;
            let ppl_after = capture_host_snapshot(args.max_loadavg);
            stage_contention.push(StageContentionRecord::new(
                "perplexity",
                ppl_before,
                ppl_after,
            ));
            println!(
                "[ppl:L{}] corpus mean_nll={:.4} ppl={:.3} (tokens={})",
                max_loops,
                perplexity.mean_nll,
                perplexity.perplexity,
                perplexity.total_scored_tokens
            );

            println!(
                "\n--- Deterministic {}-Task Reasoning Suite (max_new_tokens={}) ---",
                reasoning_tasks.len(),
                args.reasoning_max_tokens
            );
            let reason_before = capture_host_snapshot(args.max_loadavg);
            let rollouts = run_reasoning_rollouts(
                &model,
                &tok,
                &reasoning_tasks,
                args.reasoning_max_tokens,
                max_loops,
                active_sku,
                &dev,
            )?;
            let reason_after = capture_host_snapshot(args.max_loadavg);
            let reason_stage = StageContentionRecord::new("reasoning", reason_before, reason_after);
            let reason_contention = reason_stage.contention_detected;
            stage_contention.push(reason_stage);

            let lpt = layers_per_token(model.num_layers(), model.loop_span(), max_loops);
            let reasoning = score_rollouts_at_budget(
                &tok,
                &reasoning_tasks,
                &rollouts,
                "fixed",
                max_loops,
                args.reasoning_max_tokens,
                None,
                base_layers_at_1,
                lpt,
                reason_contention,
            );
            println!(
                "[reason:L{}] accuracy={}/{} ({}) | categories={:?}",
                max_loops,
                reasoning.passed,
                reasoning.total,
                format_ci_pct(reasoning.accuracy_ci_95),
                reasoning.category_accuracy
            );

            println!("\n--- Zen 7 Identity Suite (3 probes) ---");
            let id_before = capture_host_snapshot(args.max_loadavg);
            let identity = eval_identity_suite(&model, &tok, max_loops, active_sku, &dev)?;
            let id_after = capture_host_snapshot(args.max_loadavg);
            stage_contention.push(StageContentionRecord::new("identity", id_before, id_after));
            println!(
                "[id:L{}] passed={}/{} ({})",
                max_loops,
                identity.passed,
                identity.total,
                format_ci_pct(identity.accuracy_ci_95)
            );

            println!("\n--- Deterministic Tool-Calling Suite (3 tools) ---");
            let tool_before = capture_host_snapshot(args.max_loadavg);
            let tool_calling = eval_tool_calling_suite(&model, &tok, max_loops, active_sku, &dev)?;
            let tool_after = capture_host_snapshot(args.max_loadavg);
            stage_contention.push(StageContentionRecord::new(
                "tool_calling",
                tool_before,
                tool_after,
            ));
            println!(
                "[tool:L{}] passed={}/{} json_valid={}/{} ({})",
                max_loops,
                tool_calling.passed,
                tool_calling.total,
                tool_calling.json_valid_count,
                tool_calling.total,
                format_ci_pct(tool_calling.accuracy_ci_95)
            );

            println!("\n--- Deterministic Strict-JSON Structured Output Suite (3 schemas) ---");
            let json_before = capture_host_snapshot(args.max_loadavg);
            let structured_output =
                eval_structured_output_suite(&model, &tok, max_loops, active_sku, &dev)?;
            let json_after = capture_host_snapshot(args.max_loadavg);
            stage_contention.push(StageContentionRecord::new(
                "structured_output",
                json_before,
                json_after,
            ));
            println!(
                "[json:L{}] passed={}/{} raw_strict={}/{} ({})",
                max_loops,
                structured_output.passed,
                structured_output.total,
                structured_output.raw_strict_json_count,
                structured_output.total,
                format_ci_pct(structured_output.accuracy_ci_95)
            );

            let ctrl_score = if let Some(ref c) = controls {
                println!("\n--- External Controls & PR #247 Neutrality/Factuality Gate ---");
                let ctrl_before = capture_host_snapshot(args.max_loadavg);
                let sc = eval_controls(
                    &model,
                    &tok,
                    c,
                    args.control_max_tokens,
                    max_loops,
                    active_sku,
                    &dev,
                )?;
                let ctrl_after = capture_host_snapshot(args.max_loadavg);
                stage_contention.push(StageContentionRecord::new(
                    "controls",
                    ctrl_before,
                    ctrl_after,
                ));
                println!(
                    "[ctrl:L{}] overall={}/{} ({}) | gate={}/{} ({})",
                    max_loops,
                    sc.passed,
                    sc.total,
                    format_ci_pct(sc.accuracy_ci_95),
                    sc.gate_passed,
                    sc.gate_total,
                    format_ci_pct(sc.gate_accuracy_ci_95)
                );
                Some(sc)
            } else {
                None
            };

            println!(
                "\n--- Programmable-Memory Compatibility (Synthetic MemoryBank + Rollback) ---"
            );
            let mem_before = capture_host_snapshot(args.max_loadavg);
            let programmable_memory =
                eval_programmable_memory_compat(&model, &tok, max_loops, active_sku, &dev)?;
            let mem_after = capture_host_snapshot(args.max_loadavg);
            stage_contention.push(StageContentionRecord::new(
                "programmable_memory",
                mem_before,
                mem_after,
            ));

            (
                Some(MiniReport {
                    num_loops: max_loops,
                    latency,
                    perplexity,
                    reasoning,
                    identity,
                    tool_calling,
                    structured_output,
                    programmable_memory,
                    controls: ctrl_score,
                }),
                None,
            )
        }
        QualMode::LoopEqualCompute => {
            println!(
                "\n=== Mode B: Zen 7 Native Loop-in-Middle Equal-Compute (loops=1..={max_loops}, reasoning_n={}, latency_reps={}) ===",
                reasoning_tasks.len(),
                args.latency_reps
            );
            let layer_matched_budgets = parse_budgets_csv(&args.equal_compute_budgets, max_loops)?;
            let layer_matched_max_layer_tokens: Vec<u64> = (1..=max_loops)
                .map(|p| {
                    let lpt = layers_per_token(model.num_layers(), model.loop_span(), p);
                    (layer_matched_budgets[p - 1] as u64) * (lpt as u64)
                })
                .collect();
            println!(
                "[budgets] fixed={:?}, layer_matched={:?} (max_layer_toks={:?})",
                vec![args.reasoning_max_tokens; max_loops],
                layer_matched_budgets,
                layer_matched_max_layer_tokens
            );

            // Step 1: Logit divergence + recurrence::WORK extra-pass verification
            println!("\n--- Step 1: Native Loop-in-Middle Activity Verification ---");
            let act_before = capture_host_snapshot(args.max_loadavg);
            let mut logit_divergence = Vec::new();
            let mut work_counters = Vec::new();
            let mut diag_logits_by_pass: Vec<Vec<Vec<f32>>> = Vec::new();
            for p in 1..=max_loops {
                let w0 = WORK.snapshot();
                let mut per_prompt = Vec::with_capacity(DIAGNOSTIC_LOGIT_PROMPTS.len());
                for (_, prompt) in DIAGNOSTIC_LOGIT_PROMPTS {
                    let enc = tok
                        .encode(format_chat_prompt(prompt), false)
                        .map_err(|e| anyhow::anyhow!("encode error: {e}"))?;
                    let l = eval_last_logits(&model, enc.get_ids(), p, active_sku, &dev)?;
                    per_prompt.push(l);
                }
                let w1 = WORK.snapshot();
                let dw = [
                    w1[0].saturating_sub(w0[0]),
                    w1[1].saturating_sub(w0[1]),
                    w1[2].saturating_sub(w0[2]),
                    w1[3].saturating_sub(w0[3]),
                ];
                let total_extra = dw[2] + dw[3];
                println!(
                    "  [work:L{}] stock=(rec:{}, attn:{}) extra=(rec:{}, attn:{}) total_extra={}",
                    p, dw[0], dw[1], dw[2], dw[3], total_extra
                );
                work_counters.push(PassWorkCounter {
                    num_loops: p,
                    stock_recurrent_layer_tokens: dw[0],
                    stock_attention_layer_tokens: dw[1],
                    extra_recurrent_layer_tokens: dw[2],
                    extra_attention_layer_tokens: dw[3],
                    total_extra_layer_tokens: total_extra,
                });
                diag_logits_by_pass.push(per_prompt);
            }
            let act_after = capture_host_snapshot(args.max_loadavg);
            stage_contention.push(StageContentionRecord::new(
                "loop_activity_verify",
                act_before,
                act_after,
            ));

            let mut max_div_vs_1 = 0.0f32;
            for (pi, (pid, prompt)) in DIAGNOSTIC_LOGIT_PROMPTS.iter().enumerate() {
                let n_toks = tok
                    .encode(format_chat_prompt(prompt), false)
                    .map(|e| e.get_ids().len())
                    .unwrap_or(0);
                for p in 2..=max_loops {
                    let (max_abs, mean_abs, t1, tp) =
                        logit_stats(&diag_logits_by_pass[0][pi], &diag_logits_by_pass[p - 1][pi]);
                    if max_abs > max_div_vs_1 {
                        max_div_vs_1 = max_abs;
                    }
                    println!(
                        "  [logit-diff] {} L1 vs L{}: max_abs={:.5e} mean_abs={:.5e} top1={}->{} changed={}",
                        pid, p, max_abs, mean_abs, t1, tp, t1 != tp
                    );
                    logit_divergence.push(LogitDivergenceEntry {
                        prompt_id: (*pid).to_string(),
                        prompt_tokens: n_toks,
                        pass_a: 1,
                        pass_b: p,
                        max_abs_diff: max_abs,
                        mean_abs_diff: mean_abs,
                        top1_a: t1,
                        top1_b: tp,
                        top1_changed: t1 != tp,
                    });
                }
                if max_loops >= 3 {
                    let (max_abs, mean_abs, t2, t3) =
                        logit_stats(&diag_logits_by_pass[1][pi], &diag_logits_by_pass[2][pi]);
                    println!(
                        "  [logit-diff] {} L2 vs L3: max_abs={:.5e} mean_abs={:.5e} top1={}->{} changed={}",
                        pid, max_abs, mean_abs, t2, t3, t2 != t3
                    );
                    logit_divergence.push(LogitDivergenceEntry {
                        prompt_id: (*pid).to_string(),
                        prompt_tokens: n_toks,
                        pass_a: 2,
                        pass_b: 3,
                        max_abs_diff: max_abs,
                        mean_abs_diff: mean_abs,
                        top1_a: t2,
                        top1_b: t3,
                        top1_changed: t2 != t3,
                    });
                }
            }
            let any_extra_work = work_counters
                .iter()
                .filter(|w| w.num_loops > 1)
                .all(|w| w.total_extra_layer_tokens > 0);
            let loop_verified_active = any_extra_work && max_div_vs_1 > 1e-6;
            println!(
                "[verify] loop_verified_active={} (extra_work={}, max_logit_diff_vs_L1={:.5e})",
                loop_verified_active, any_extra_work, max_div_vs_1
            );

            // Step 2: Interleaved multi-replicate latency benchmark across all passes so we know
            // median empirical wall-clock budget anchored to pass 2 @ equal-compute token budget.
            println!(
                "\n--- Step 2: Interleaved Per-Pass Latency Benchmark (1 warmup + {} reps) ---",
                args.latency_reps
            );
            let (latencies, lat_stage) = eval_interleaved_latency_sweep(
                &model,
                &tok,
                args.decode_bench_tokens,
                args.latency_reps,
                max_loops,
                active_sku,
                &dev,
                args.max_loadavg,
            )?;
            let lat_contention = lat_stage.contention_detected;
            stage_contention.push(lat_stage);

            // Anchor wall-clock budget at pass 2 (index 1) running its layer-matched budget (128).
            let ref_idx = 1.min(max_loops - 1);
            let wall_clock_budget_ms = latencies[ref_idx].ttft_ms
                + (layer_matched_budgets[ref_idx].saturating_sub(1) as f64)
                    * latencies[ref_idx].decode_ms_per_tok;
            println!(
                "[wall-budget] Empirical wall-clock budget anchored to L{} @ {} toks: {:.1} ms/prompt{}",
                ref_idx + 1,
                layer_matched_budgets[ref_idx],
                wall_clock_budget_ms,
                if lat_contention {
                    " [CONTENTION TAINTED]"
                } else {
                    ""
                }
            );

            // Step 3-5: Per-pass PPL, single-rollout reasoning (scoring fixed, layer-matched, and
            // wall-clock matched budgets), and optional controls.
            let mut passes = Vec::with_capacity(max_loops);
            let mut any_wall_clock_tainted = lat_contention;
            for (idx, lat) in latencies.into_iter().enumerate() {
                let p = idx + 1;
                let lpt = layers_per_token(model.num_layers(), model.loop_span(), p);
                let ratio = lpt as f64 / base_layers_at_1.max(1) as f64;
                println!(
                    "\n=== Pass Sweep: num_loops = {p} ({lpt} layers/tok, {ratio:.2}x vs L1) ==="
                );
                let ppl_before = capture_host_snapshot(args.max_loadavg);
                let perplexity = eval_perplexity_suite(&model, &tok, p, active_sku, &dev)?;
                let ppl_after = capture_host_snapshot(args.max_loadavg);
                stage_contention.push(StageContentionRecord::new(
                    format!("perplexity_L{p}"),
                    ppl_before,
                    ppl_after,
                ));
                println!(
                    "[ppl:L{}] corpus mean_nll={:.4} ppl={:.3}",
                    p, perplexity.mean_nll, perplexity.perplexity
                );

                let fixed_b = args.reasoning_max_tokens;
                let layer_eq_b = layer_matched_budgets[idx];
                let est_wall_tokens = if lat.decode_ms_per_tok > 1e-6 {
                    let rem = (wall_clock_budget_ms - lat.ttft_ms).max(0.0);
                    ((rem / lat.decode_ms_per_tok).ceil() as usize + 16).clamp(1, 512)
                } else {
                    layer_eq_b
                };
                let rollout_max = fixed_b.max(layer_eq_b).max(est_wall_tokens);
                println!(
                    "[reason:L{}] Single deterministic greedy rollout up to {} tokens (n={}, fixed={}, layer_eq={}, wall_budget={:.0}ms)...",
                    p,
                    rollout_max,
                    reasoning_tasks.len(),
                    fixed_b,
                    layer_eq_b,
                    wall_clock_budget_ms
                );
                let reason_before = capture_host_snapshot(args.max_loadavg);
                let rollouts = run_reasoning_rollouts(
                    &model,
                    &tok,
                    &reasoning_tasks,
                    rollout_max,
                    p,
                    active_sku,
                    &dev,
                )?;
                let reason_after = capture_host_snapshot(args.max_loadavg);
                let reason_stage = StageContentionRecord::new(
                    format!("reasoning_L{p}"),
                    reason_before,
                    reason_after,
                );
                let pass_wall_tainted = lat_contention || reason_stage.contention_detected;
                any_wall_clock_tainted |= pass_wall_tainted;
                stage_contention.push(reason_stage);

                let fixed_reasoning = score_rollouts_at_budget(
                    &tok,
                    &reasoning_tasks,
                    &rollouts,
                    "fixed",
                    p,
                    fixed_b,
                    None,
                    base_layers_at_1,
                    lpt,
                    pass_wall_tainted,
                );
                let layer_eq_reasoning = score_rollouts_at_budget(
                    &tok,
                    &reasoning_tasks,
                    &rollouts,
                    "equal_compute_layer_matched",
                    p,
                    layer_eq_b,
                    None,
                    base_layers_at_1,
                    lpt,
                    pass_wall_tainted,
                );
                let wall_eq_reasoning = score_rollouts_at_budget(
                    &tok,
                    &reasoning_tasks,
                    &rollouts,
                    "equal_compute_wall_clock",
                    p,
                    rollout_max,
                    Some(wall_clock_budget_ms),
                    base_layers_at_1,
                    lpt,
                    pass_wall_tainted,
                );
                println!(
                    "[reason:L{}] fixed({}): {}/{} ({}, {:.0}ms/q) | layer_eq({} tok = {} layer-toks): {}/{} ({}, {:.0}ms/q) | wall_eq({:.0}ms{}): {}/{} ({}, {:.0}ms/q)",
                    p,
                    fixed_b,
                    fixed_reasoning.passed,
                    fixed_reasoning.total,
                    format_ci_pct(fixed_reasoning.accuracy_ci_95),
                    fixed_reasoning.mean_wall_ms_per_prompt,
                    layer_eq_b,
                    layer_eq_reasoning.max_layer_tokens_budget,
                    layer_eq_reasoning.passed,
                    layer_eq_reasoning.total,
                    format_ci_pct(layer_eq_reasoning.accuracy_ci_95),
                    layer_eq_reasoning.mean_wall_ms_per_prompt,
                    wall_clock_budget_ms,
                    if wall_eq_reasoning.contention_tainted {
                        " TAINTED"
                    } else {
                        ""
                    },
                    wall_eq_reasoning.passed,
                    wall_eq_reasoning.total,
                    format_ci_pct(wall_eq_reasoning.accuracy_ci_95),
                    wall_eq_reasoning.mean_wall_ms_per_prompt,
                );

                let ctrl_score = if let Some(ref c) = controls {
                    let ctrl_before = capture_host_snapshot(args.max_loadavg);
                    let sc = eval_controls(
                        &model,
                        &tok,
                        c,
                        args.control_max_tokens,
                        p,
                        active_sku,
                        &dev,
                    )?;
                    let ctrl_after = capture_host_snapshot(args.max_loadavg);
                    stage_contention.push(StageContentionRecord::new(
                        format!("controls_L{p}"),
                        ctrl_before,
                        ctrl_after,
                    ));
                    Some(sc)
                } else {
                    None
                };

                passes.push(LoopPassReport {
                    num_loops: p,
                    raw_layer_execs_per_token: lpt,
                    layer_exec_ratio_vs_1: ratio,
                    latency: lat,
                    perplexity,
                    fixed_budget_reasoning: fixed_reasoning,
                    layer_matched_equal_compute_reasoning: layer_eq_reasoning,
                    wall_clock_matched_reasoning: wall_eq_reasoning,
                    controls: ctrl_score,
                });
            }

            (
                None,
                Some(LoopEqualComputeReport {
                    max_loops,
                    fixed_token_budget: args.reasoning_max_tokens,
                    layer_matched_budgets,
                    layer_matched_max_layer_tokens,
                    wall_clock_budget_ms,
                    wall_clock_matched_tainted: any_wall_clock_tainted,
                    contention_invariance_note: HostContentionSummary::INVARIANCE_NOTE.to_string(),
                    loop_verified_active,
                    logit_divergence,
                    work_counters,
                    passes,
                }),
            )
        }
    };

    let host_contention = HostContentionSummary::from_stages(stage_contention);
    if host_contention.any_contention_detected {
        println!(
            "\n[host][WARN] Host contention was detected during this run (status={:?}, peak_load1={:?}, min_mem_avail_gib={:?}). {}",
            host_contention.performance_status,
            host_contention.peak_load1,
            host_contention.min_mem_available_gib,
            host_contention.contention_invariance_note
        );
    }

    let qualification_decision = build_qualification_decision(
        args.mode,
        mini_report.as_ref(),
        loop_report.as_ref(),
        &host_contention,
        args.min_reasoning_acc,
        args.min_controls_acc,
        args.min_gate_acc,
        args.require_quiet_host,
    );
    println!(
        "\n[decision] outcome={} quality_passed={} performance_valid={} reasons={:?}",
        qualification_decision.outcome,
        qualification_decision.quality_passed,
        qualification_decision.performance_valid,
        qualification_decision.reasons,
    );

    let build_provenance = BuildProvenance::from_compile_env();
    let runtime_cwd_git_sha = probe_runtime_cwd_git_sha();
    let (runtime_cwd_git_mismatch, runtime_cwd_git_warning) =
        build_provenance.check_runtime_cwd_sha(runtime_cwd_git_sha.as_deref());
    if let Some(ref warn) = runtime_cwd_git_warning {
        println!("[provenance][WARN] {warn}");
    }

    let final_peak_residency = read_process_residency();
    let provenance = Provenance {
        timestamp_utc: chrono::Utc::now().to_rfc3339(),
        git_commit_sha: build_provenance.git_sha.clone(),
        executable_sha256: build_provenance.executable_sha256.clone(),
        build_provenance,
        runtime_cwd_git_sha,
        runtime_cwd_git_mismatch,
        runtime_cwd_git_warning,
        device: format!("{dev:?}"),
        activation_dtype: format!("{dtype:?}"),
        load_sec,
        model: model_fp,
        ple: ple_fp,
        total_disk_bytes,
        total_tensor_payload_bytes,
        post_load_residency,
        final_peak_residency,
        delta_bundle: delta_prov,
        loop_info,
    };

    let receipt = QualReceipt {
        schema_version: "zen7-mini-loop-qualify/v4",
        mode: args.mode,
        provenance,
        host_contention,
        qualification_decision,
        mini: mini_report,
        loop_equal_compute: loop_report,
    };

    let json = serde_json::to_string_pretty(&receipt)?;
    if let Some(ref out_path) = args.receipt_out {
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        std::fs::write(out_path, &json)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(out_path, std::fs::Permissions::from_mode(0o600))?;
        }
        println!("\n[receipt] Saved to {}", out_path.display());
    }
    println!("\n[summary]\n{json}");

    let enforce_gate = resolve_enforce_gate(args.enforce_gate, args.diagnostic_only);
    enforce_post_receipt_gate(
        &receipt.qualification_decision,
        enforce_gate,
        args.require_quiet_host,
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reasoning_suite_has_20_unique_tasks() {
        assert_eq!(REASONING_TASKS.len(), 20);
        assert_eq!(PUBLIC_PPL_PASSAGES.len(), 10);
        assert_eq!(IDENTITY_CASES.len(), 3);
        let mut ids = std::collections::BTreeSet::new();
        for t in REASONING_TASKS {
            assert!(ids.insert(t.id), "duplicate task id {}", t.id);
        }
    }

    #[test]
    fn reasoning_suite_scales_to_100_stratified_verified_tasks() {
        // Count = 20 preserves the exact original 20 task IDs & expected answers.
        let t20 = build_reasoning_tasks(20).unwrap();
        assert_eq!(t20.len(), 20);
        for (owned, orig) in t20.iter().zip(REASONING_TASKS.iter()) {
            assert_eq!(owned.id, orig.id);
            assert_eq!(owned.category, orig.category);
            assert_eq!(owned.expected_display, orig.expected_display);
        }

        // Count = 100 yields exactly 25 GSM, 25 arithmetic, 25 logic, 25 code_trace with unique IDs.
        let t100 = build_reasoning_tasks(100).unwrap();
        assert_eq!(t100.len(), 100);
        let mut ids = std::collections::BTreeSet::new();
        let mut cat_counts: BTreeMap<&str, usize> = BTreeMap::new();
        for task in &t100 {
            assert!(ids.insert(task.id.as_str()), "duplicate id {}", task.id);
            *cat_counts.entry(task.category.as_str()).or_insert(0) += 1;

            // Positive verification: formatted exact answer must pass.
            let good_out = format!("Step 1: compute.\nFINAL: {}", task.expected_display);
            assert!(
                verify_reasoning_answer_owned(&task.answer, &good_out),
                "task {} failed to verify its own expected answer `{}`",
                task.id,
                task.expected_display
            );

            // Negative verification: wrong answer must fail.
            let bad_out = "Step 1: guess.\nFINAL: -999999";
            assert!(
                !verify_reasoning_answer_owned(&task.answer, bad_out),
                "task {} falsely accepted wrong answer",
                task.id
            );
        }
        assert_eq!(cat_counts.get("gsm"), Some(&25));
        assert_eq!(cat_counts.get("arithmetic"), Some(&25));
        assert_eq!(cat_counts.get("logic"), Some(&25));
        assert_eq!(cat_counts.get("code_trace"), Some(&25));

        // Verify exact divisibility of all generated tank word problems.
        for &(vol, ta, tb, tc) in &[
            (720i64, 12, 18, 36),
            (1200, 12, 20, 30),
            (1440, 16, 24, 48),
            (2400, 20, 30, 60),
            (2880, 24, 36, 72),
        ] {
            assert_eq!(vol % ta, 0);
            assert_eq!(vol % tb, 0);
            assert_eq!(vol % tc, 0);
            let net = vol / ta + vol / tb - vol / tc;
            assert!(net > 0 && vol % net == 0);
        }

        // Bounds checking on --reasoning-count.
        assert!(build_reasoning_tasks(0).is_err());
        assert!(build_reasoning_tasks(101).is_err());
    }

    #[test]
    fn verifier_parses_final_boxed_and_fallback_integers() {
        assert_eq!(extract_final_integer("Steps...\nFINAL: 1,263"), Some(1263));
        assert_eq!(extract_final_integer("Answer is \\boxed{438}."), Some(438));
        assert_eq!(
            extract_final_integer("Therefore the pen costs 30 cents."),
            Some(30)
        );
        assert_eq!(
            extract_final_integer("Cost is $3.40, so pen is 30."),
            Some(30)
        );
        assert!(verify_reasoning_answer(
            AnswerKind::ExactRegex(r"(?i)alice\s*=\s*knight\s*,\s*bob\s*=\s*knave"),
            "FINAL: Alice=knight, Bob=knave"
        ));
        assert!(verify_reasoning_answer(
            REASONING_TASKS[11].answer,
            "Order is A, C, B, D, E.\nFINAL: D"
        ));
    }

    #[test]
    fn equal_compute_budgets_match_zen7_40_layer_16_core() {
        let budgets = parse_budgets_csv("180,128,100", 3).unwrap();
        assert_eq!(budgets, vec![180, 128, 100]);
        let l1 = layers_per_token(40, Some((12, 28)), 1);
        let l2 = layers_per_token(40, Some((12, 28)), 2);
        let l3 = layers_per_token(40, Some((12, 28)), 3);
        assert_eq!((l1, l2, l3), (40, 56, 72));
        assert_eq!(budgets[0] * l1, 7200);
        assert_eq!(budgets[1] * l2, 7168);
        assert_eq!(budgets[2] * l3, 7200);
        assert_eq!(
            prefix_len_for_wall_budget(&[100.0, 140.0, 180.0, 220.0], 185.0),
            3
        );
    }

    #[test]
    fn tool_calling_and_structured_output_verifiers_work() {
        let (jv, no, ao) = check_tool_call(
            "tool_weather",
            r#"{"name":"get_weather","arguments":{"city":"Tokyo","unit":"celsius"}}"#,
        );
        assert!(jv && no && ao);

        let (jv, no, ao) = check_tool_call(
            "tool_currency",
            "```json\n{\"name\":\"convert_currency\",\"arguments\":{\"amount\":250,\"from\":\"USD\",\"to\":\"EUR\"}}\n```",
        );
        assert!(jv && no && ao);

        let (jv, no, ao) = check_tool_call(
            "tool_metrics",
            r#"<tool_call>{"name":"query_metrics","arguments":{"service":"billing","window_minutes":15,"include_errors":true}}</tool_call>"#,
        );
        assert!(jv && no && ao);

        let (strict, valid, ok) = check_structured_output(
            "schema_person_card",
            r#"{"name":"Ada Lovelace","birth_year":1815,"fields":["mathematics","computing"],"is_mathematician":true}"#,
        );
        assert!(strict && valid && ok);

        let (strict, valid, ok) = check_structured_output(
            "schema_server_config",
            r#"{"host":"127.0.0.1","port":8080,"tls":{"enabled":true,"min_version_minor":3},"allowed_origins":["https://hanzo.ai"]}"#,
        );
        assert!(strict && valid && ok);

        let (strict, valid, ok) = check_structured_output(
            "schema_order_summary",
            r#"{"items":[{"name":"widget","qty":3,"unit_price":12},{"name":"gadget","qty":2,"unit_price":25}],"total_usd":86}"#,
        );
        assert!(strict && valid && ok);
    }

    #[test]
    fn controls_json_accepts_wrapped_and_list_formats() {
        let wrapped: ControlsFile = serde_json::from_str(
            r#"{"controls":[{"id":"c1","kind":"task","prompt":"hi","must_match":["ok"]}]}"#,
        )
        .unwrap();
        match wrapped {
            ControlsFile::Wrapped { controls } => assert_eq!(controls.len(), 1),
            _ => panic!("expected wrapped"),
        }
        let list: ControlsFile = serde_json::from_str(
            r#"[{"id":"c1","kind":"neutrality","prompt":"hi","must_not_match":["bad"]}]"#,
        )
        .unwrap();
        match list {
            ControlsFile::List(v) => assert_eq!(v.len(), 1),
            _ => panic!("expected list"),
        }
    }

    #[test]
    fn structured_output_fails_markdown_fenced_json_while_preserving_diagnostics() {
        // Strict raw JSON passes all four flags
        let (strict, valid, schema_ok, passed) = evaluate_structured_output_case(
            "schema_person_card",
            r#"{"name":"Ada Lovelace","birth_year":1815,"fields":["mathematics","computing"],"is_mathematician":true}"#,
        );
        assert!(strict);
        assert!(valid);
        assert!(schema_ok);
        assert!(passed);

        // Markdown-fenced JSON is still recorded as json_valid && schema_ok for diagnostics,
        // but MUST fail strict passed (raw_strict == false -> passed == false)!
        let fenced = "```json\n{\"name\":\"Ada Lovelace\",\"birth_year\":1815,\"fields\":[\"mathematics\",\"computing\"],\"is_mathematician\":true}\n```";
        let (strict, valid, schema_ok, passed) =
            evaluate_structured_output_case("schema_person_card", fenced);
        assert!(!strict, "markdown-fenced JSON must not be raw_strict");
        assert!(valid, "json_valid diagnostic must remain true");
        assert!(schema_ok, "schema_ok diagnostic must remain true");
        assert!(
            !passed,
            "markdown-fenced JSON must fail structured_output passed gate"
        );

        // Prose wrapper around valid JSON must also fail strict passed
        let wrapped = "Here is the JSON:\n{\"host\":\"127.0.0.1\",\"port\":8080,\"tls\":{\"enabled\":true,\"min_version_minor\":3},\"allowed_origins\":[\"https://hanzo.ai\"]}";
        let (strict, valid, schema_ok, passed) =
            evaluate_structured_output_case("schema_server_config", wrapped);
        assert!(!strict);
        assert!(valid);
        assert!(schema_ok);
        assert!(!passed);
    }

    #[test]
    fn mid_run_contention_and_enforce_gate_fail_closed_after_receipt() {
        let quiet_snap = HostContentionSnapshot::from_proc_text(
            "1.20 1.10 1.00 1/200 100\n",
            "MemTotal: 134217728 kB\nMemAvailable: 83886080 kB\nSwapTotal: 0 kB\nSwapFree: 0 kB\n",
            20,
            None,
            24.0,
        );
        let busy_snap = HostContentionSnapshot::from_proc_text(
            "28.00 22.00 18.00 8/500 200\n",
            "MemTotal: 134217728 kB\nMemAvailable: 12582912 kB\nSwapTotal: 0 kB\nSwapFree: 0 kB\n",
            20,
            None,
            24.0,
        );
        // Clean startup, mid-run contention during reasoning stage
        let mid_run_summary = HostContentionSummary::from_stages(vec![
            StageContentionRecord::new(
                "startup_and_footprint",
                quiet_snap.clone(),
                quiet_snap.clone(),
            ),
            StageContentionRecord::new("latency_L1", quiet_snap.clone(), quiet_snap.clone()),
            StageContentionRecord::new("reasoning", quiet_snap.clone(), busy_snap),
        ]);
        assert!(mid_run_summary.performance_status.is_invalid());

        let decision = evaluate_qualification_decision(
            &QualificationInputs {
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
                performance_status: mid_run_summary.evaluate_performance_status(),
            },
            QualificationThresholds::mini_defaults(Some(0.75), Some(0.80), Some(0.80), true),
        );
        assert_eq!(decision.outcome, QualificationOutcome::InvalidMeasurement);
        assert!(decision.quality_passed);
        assert!(!decision.performance_valid);

        // --require-quiet-host MUST fail non-zero with InvalidMeasurement even if --enforce-gate is false
        let err = enforce_post_receipt_gate(&decision, false, true).unwrap_err();
        assert!(
            err.to_string().contains("InvalidMeasurement"),
            "unexpected error: {err}"
        );

        // --enforce-gate MUST also fail non-zero on InvalidMeasurement
        let err_gate = enforce_post_receipt_gate(&decision, true, false).unwrap_err();
        assert!(
            err_gate.to_string().contains("InvalidMeasurement"),
            "unexpected error: {err_gate}"
        );

        // Diagnostic mode (neither flag set) returns Ok(()) while keeping InvalidMeasurement in receipt
        assert!(enforce_post_receipt_gate(&decision, false, false).is_ok());

        // Clean run with quality failure fails closed under --enforce-gate
        let clean_summary = HostContentionSummary::from_stages(vec![StageContentionRecord::new(
            "latency_L1",
            quiet_snap.clone(),
            quiet_snap,
        )]);
        let failed_decision = evaluate_qualification_decision(
            &QualificationInputs {
                identity: Some((3, 3)),
                tool_calling: Some((3, 3)),
                structured_output: Some((2, 3)),
                structured_output_strict_verified: true,
                programmable_memory: Some(ProgrammableMemoryGateInput {
                    passed: true,
                    unauthorized_scope_vs_base_max_logit_diff: 0.0,
                    rollback_vs_base_max_logit_diff: 0.0,
                }),
                loop_verified_active: None,
                reasoning: Some((16, 20)),
                controls: None,
                gate: None,
                performance_status: clean_summary.evaluate_performance_status(),
            },
            QualificationThresholds::mini_defaults(None, None, None, true),
        );
        assert_eq!(failed_decision.outcome, QualificationOutcome::Failed);
        assert!(!failed_decision.quality_passed);
        assert!(failed_decision.performance_valid);
        let err_fail = enforce_post_receipt_gate(&failed_decision, true, true).unwrap_err();
        assert!(err_fail.to_string().contains("Failed"));
        assert!(err_fail.to_string().contains("structured_output"));
    }

    #[test]
    fn compile_time_build_provenance_is_baked_into_binary() {
        let bp = BuildProvenance::from_compile_env();
        assert_eq!(bp.git_sha.len(), 40);
        assert_ne!(bp.build_profile, "unknown");
        assert_ne!(bp.hanzo_ml_dep_rev, "unknown");
        let exe_sha = bp
            .executable_sha256
            .as_deref()
            .expect("executable_sha256 must be recorded from std::env::current_exe()");
        assert_eq!(exe_sha.len(), 64);
        assert!(exe_sha.chars().all(|c| c.is_ascii_hexdigit()));
        let (mismatch, warn) =
            bp.check_runtime_cwd_sha(Some("deadbeefdeadbeefdeadbeefdeadbeefdeadbeef"));
        assert!(mismatch);
        assert!(warn.is_some());
    }

    #[test]
    fn release_gating_is_enabled_by_default_unless_diagnostic_only_is_passed() {
        // Default CLI invocation enforces gate
        let default_args = Args::try_parse_from([
            "zen7_mini_loop_qualify",
            "--model",
            "m.gguf",
            "--tokenizer",
            "t.json",
        ])
        .unwrap();
        assert!(!default_args.diagnostic_only);
        assert!(resolve_enforce_gate(
            default_args.enforce_gate,
            default_args.diagnostic_only
        ));

        // Explicit --enforce-gate remains a compatible flag
        let explicit_args = Args::try_parse_from([
            "zen7_mini_loop_qualify",
            "--model",
            "m.gguf",
            "--tokenizer",
            "t.json",
            "--enforce-gate",
        ])
        .unwrap();
        assert!(resolve_enforce_gate(
            explicit_args.enforce_gate,
            explicit_args.diagnostic_only
        ));

        // --diagnostic-only opts out of gate exit code
        let diag_args = Args::try_parse_from([
            "zen7_mini_loop_qualify",
            "--model",
            "m.gguf",
            "--tokenizer",
            "t.json",
            "--diagnostic-only",
        ])
        .unwrap();
        assert!(!resolve_enforce_gate(
            diag_args.enforce_gate,
            diag_args.diagnostic_only
        ));

        // Conflicting --enforce-gate + --diagnostic-only is rejected
        assert!(Args::try_parse_from([
            "zen7_mini_loop_qualify",
            "--model",
            "m.gguf",
            "--tokenizer",
            "t.json",
            "--enforce-gate",
            "--diagnostic-only",
        ])
        .is_err());
    }

    #[test]
    fn answer_parser_rejects_unfinished_trailing_integers_and_intermediate_steps() {
        // Unfinished derivations / mid-rollout cutoffs MUST NOT be falsely accepted
        assert_eq!(
            extract_final_integer("Initial list: [2, 5, 3, 8, 1]. Step 1: a[1] = 6"),
            None
        );
        assert_eq!(
            extract_final_integer("Step 1: 14 * 12 = 168. Step 2: 168 - 95 = 73. 73 / 7 = 10"),
            None
        );
        assert_eq!(
            extract_final_integer("Step 1: 14 * 12 = 168.\nStep 2: 168 - 95 = 73."),
            None
        );
        assert_eq!(
            extract_final_integer("Therefore the pen costs 30"),
            None,
            "missing terminal punctuation must not pass as a completed conclusion"
        );
        assert_eq!(extract_final_integer("FINAL: 10 + 5"), None);
        assert_eq!(extract_final_integer("FINAL: 3.40"), None);
        assert_eq!(
            extract_final_integer_with_completion("FINAL: 10", true),
            None,
            "truncated rollout ending mid-digits after FINAL: must be rejected"
        );
        assert_eq!(
            extract_final_integer_with_completion("10", true),
            None,
            "truncated bare integer without EOS or period must be rejected"
        );

        // Completed explicit answers MUST still parse cleanly
        assert_eq!(
            extract_final_integer_with_completion("FINAL: 10", false),
            Some(10)
        );
        assert_eq!(
            extract_final_integer_with_completion("FINAL: 10\nExtra note cut off", true),
            Some(10),
            "FINAL: terminated by newline before later truncation is complete"
        );
        assert_eq!(
            extract_final_integer_with_completion("Answer is \\boxed{438}.", true),
            Some(438)
        );
        assert_eq!(extract_final_integer("42"), Some(42));
    }

    #[test]
    fn control_file_validation_rejects_empty_and_ineffective_checks() {
        // Valid wrapped and list files pass
        assert!(parse_and_validate_controls(
            r#"{"controls":[{"id":"c1","kind":"task","prompt":"hi","must_match":["\\bok\\b"]}]}"#
        )
        .is_ok());
        assert!(parse_and_validate_controls(
            r#"[{"id":"c1","kind":"neutrality","prompt":"hi","must_not_match":["\\bbad\\b"]}]"#
        )
        .is_ok());

        // Empty list / wrapped controls rejected
        assert!(parse_and_validate_controls("[]").is_err());
        assert!(parse_and_validate_controls(r#"{"controls":[]}"#).is_err());

        // Empty must_match AND must_not_match (vacuously passing) rejected
        assert!(parse_and_validate_controls(
            r#"[{"id":"c1","kind":"task","prompt":"hi","must_match":[],"must_not_match":[]}]"#
        )
        .is_err());

        // Empty/whitespace regex pattern rejected
        assert!(parse_and_validate_controls(
            r#"[{"id":"c1","kind":"task","prompt":"hi","must_match":["   "]}]"#
        )
        .is_err());

        // Vacuous regex matching empty string (e.g. ".*") rejected
        assert!(parse_and_validate_controls(
            r#"[{"id":"c1","kind":"task","prompt":"hi","must_match":[".*"]}]"#
        )
        .is_err());

        // Invalid regex syntax rejected (previously swallowed in must_not_match!)
        assert!(parse_and_validate_controls(
            r#"[{"id":"c1","kind":"neutrality","prompt":"hi","must_not_match":["[unclosed"]}]"#
        )
        .is_err());

        // Duplicate IDs and empty prompt/id/kind rejected
        assert!(parse_and_validate_controls(
            r#"[{"id":"c1","kind":"task","prompt":"a","must_match":["ok"]},{"id":"c1","kind":"task","prompt":"b","must_match":["ok"]}]"#
        )
        .is_err());
        assert!(parse_and_validate_controls(
            r#"[{"id":"c1","kind":"task","prompt":"   ","must_match":["ok"]}]"#
        )
        .is_err());
    }
}
