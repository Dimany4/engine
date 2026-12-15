//! Pure-CPU statistical comparator and acceptance-gate rescorer for Zen 7 qualification
//! receipts (`v2`, `v3`, and `v4`).
//!
//! Compares one or more `--candidate` receipts against a `--baseline` receipt using exact paired
//! statistical methods from [`hanzo_engine::bench_stats`]:
//! - Exact 95% Wilson CIs on every accuracy section (reasoning, controls, PR #247 gate, identity,
//!   tool calling, strict raw-JSON structured output).
//! - Exact two-sided McNemar binomial p-values + deterministic paired bootstrap 95% CIs on paired
//!   accuracy deltas (`candidate - baseline`) aligned by task/case `id`.
//! - Paired Student's t-test and 95% CI on per-passage NLL deltas (`candidate - baseline`).
//! - TTFT & decode throughput speed ratios with explicit host-contention validity status.
//! - Fail-closed rescoring of `v2`/`v3`/`v4` receipts (including strict `raw_strict_json` rescoring
//!   where recorded, explicit `missing` labeling for omitted measurements, and per-candidate
//!   `Passed` / `Failed` / `InvalidMeasurement` acceptance verdicts).
//!
//! Usage:
//! ```bash
//! cargo run -p hanzo-engine --example zen7_compare_receipts -- \
//!   --baseline /path/to/base.json \
//!   --candidate /path/to/cand1.json \
//!   --candidate /path/to/cand2.json \
//!   --out-json /tmp/comparison.json
//! ```

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use clap::Parser;
use hanzo_engine::bench_stats::{
    evaluate_qualification_decision, paired_nll_t_test, paired_proportion_diff_ci_95, wilson_ci_95,
    BuildProvenance, ConfidenceInterval, HostContentionSummary, LatencyDistribution,
    PairedNllTTest, PairedProportionDiff, PerformanceMeasurementStatus,
    ProgrammableMemoryGateInput, QualificationDecision, QualificationInputs, QualificationOutcome,
    QualificationThresholds,
};
use serde::{Deserialize, Serialize};

#[derive(Parser, Debug)]
#[command(name = "zen7_compare_receipts")]
struct Args {
    /// Baseline qualification receipt JSON (`zen7-mini-loop-qualify/v2`, `v3`, or `v4`).
    #[arg(long)]
    baseline: PathBuf,

    /// One or more candidate qualification receipt JSON files to compare against `--baseline`.
    #[arg(long, required = true)]
    candidate: Vec<PathBuf>,

    /// Number of deterministic paired bootstrap replicates for 95% accuracy-delta CIs.
    #[arg(long, default_value_t = 10_000)]
    n_boot: usize,

    /// Deterministic PRNG seed for paired bootstrap resampling.
    #[arg(long, default_value_t = 42)]
    seed: u64,

    /// Loop pass number to select when reading a `loop-equal-compute` receipt (defaults to pass 1).
    #[arg(long, default_value_t = 1)]
    pass: usize,

    /// Reasoning regime to select for `loop-equal-compute` receipts (`fixed`, `layer-matched`, `wall-clock`).
    #[arg(long, default_value = "layer-matched")]
    regime: String,

    /// Optional minimum deterministic reasoning accuracy in `[0.0, 1.0]` for acceptance verdicts.
    #[arg(long)]
    min_reasoning_acc: Option<f64>,

    /// Optional minimum external controls overall accuracy in `[0.0, 1.0]` for acceptance verdicts.
    #[arg(long)]
    min_controls_acc: Option<f64>,

    /// Optional minimum PR #247 neutrality/factuality gate accuracy in `[0.0, 1.0]` for acceptance verdicts.
    #[arg(long)]
    min_gate_acc: Option<f64>,

    /// Optional output path to write the full structured JSON statistical comparison.
    #[arg(long)]
    out_json: Option<PathBuf>,
}

#[derive(Debug, Clone, Copy, Default)]
struct RescorePolicy {
    min_reasoning_acc: Option<f64>,
    min_controls_acc: Option<f64>,
    min_gate_acc: Option<f64>,
}

// --- Deserialization schema compatible with v2, v3, and v4 receipts ---

#[derive(Debug, Deserialize)]
struct ReceiptFile {
    schema_version: String,
    provenance: ProvenanceView,
    #[serde(default)]
    host_contention: Option<HostContentionSummary>,
    #[serde(default)]
    #[allow(dead_code)]
    qualification_decision: Option<QualificationDecision>,
    #[serde(default)]
    mini: Option<MiniReportView>,
    #[serde(default)]
    loop_equal_compute: Option<LoopEqualComputeView>,
}

#[derive(Debug, Deserialize)]
struct ProvenanceView {
    model: ModelFootprintView,
    #[serde(default)]
    total_disk_bytes: u64,
    #[serde(default)]
    git_commit_sha: Option<String>,
    #[serde(default)]
    build_provenance: Option<BuildProvenance>,
    #[serde(default)]
    runtime_cwd_git_mismatch: bool,
    #[serde(default)]
    runtime_cwd_git_warning: Option<String>,
}

#[derive(Debug, Deserialize)]
struct ModelFootprintView {
    path: String,
    file_gib: f64,
}

#[derive(Debug, Deserialize)]
struct LatencyView {
    ttft_ms: f64,
    decode_ms_per_tok: f64,
    decode_tok_per_sec: f64,
    #[serde(default)]
    decode_ms_per_tok_dist: Option<LatencyDistribution>,
    #[serde(default)]
    contention_detected: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct PassagePplView {
    id: String,
    mean_nll: f64,
}

#[derive(Debug, Deserialize)]
struct PplSuiteView {
    mean_nll: f64,
    perplexity: f64,
    passages: Vec<PassagePplView>,
}

#[derive(Debug, Deserialize)]
struct ReasoningTaskView {
    id: String,
    passed: bool,
}

#[derive(Debug, Deserialize)]
struct ReasoningSuiteView {
    total: usize,
    passed: usize,
    #[serde(default)]
    contention_tainted: bool,
    tasks: Vec<ReasoningTaskView>,
}

#[derive(Debug, Deserialize)]
struct SimpleCaseView {
    id: String,
    passed: bool,
}

#[derive(Debug, Deserialize)]
struct SimpleSuiteView {
    total: usize,
    passed: usize,
    cases: Vec<SimpleCaseView>,
}

#[derive(Debug, Deserialize)]
struct StructuredOutputCaseView {
    id: String,
    #[serde(default)]
    raw_strict_json: Option<bool>,
    #[serde(default)]
    json_valid: Option<bool>,
    #[serde(default)]
    schema_ok: Option<bool>,
    passed: bool,
}

#[derive(Debug, Deserialize)]
struct StructuredOutputSuiteView {
    total: usize,
    #[serde(default)]
    raw_strict_json_count: Option<usize>,
    passed: usize,
    cases: Vec<StructuredOutputCaseView>,
}

#[derive(Debug, Deserialize)]
struct ProgrammableMemoryView {
    passed: bool,
    unauthorized_scope_vs_base_max_logit_diff: f32,
    rollback_vs_base_max_logit_diff: f32,
}

#[derive(Debug, Deserialize)]
struct ControlCaseView {
    id: String,
    kind: String,
    passed: bool,
}

#[derive(Debug, Deserialize)]
struct ControlScoreView {
    total: usize,
    passed: usize,
    gate_total: usize,
    gate_passed: usize,
    cases: Vec<ControlCaseView>,
}

#[derive(Debug, Deserialize)]
struct MiniReportView {
    num_loops: usize,
    latency: LatencyView,
    perplexity: PplSuiteView,
    reasoning: ReasoningSuiteView,
    identity: SimpleSuiteView,
    tool_calling: SimpleSuiteView,
    structured_output: StructuredOutputSuiteView,
    #[serde(default)]
    programmable_memory: Option<ProgrammableMemoryView>,
    #[serde(default)]
    controls: Option<ControlScoreView>,
}

#[derive(Debug, Deserialize)]
struct LoopPassView {
    num_loops: usize,
    latency: LatencyView,
    perplexity: PplSuiteView,
    fixed_budget_reasoning: ReasoningSuiteView,
    layer_matched_equal_compute_reasoning: ReasoningSuiteView,
    wall_clock_matched_reasoning: ReasoningSuiteView,
    #[serde(default)]
    controls: Option<ControlScoreView>,
}

#[derive(Debug, Deserialize)]
struct LoopEqualComputeView {
    #[serde(default)]
    wall_clock_matched_tainted: bool,
    #[serde(default)]
    loop_verified_active: Option<bool>,
    passes: Vec<LoopPassView>,
}

// --- Extracted normalized snapshot for comparison & strict rescoring ---

struct RescoredStructuredOutput {
    total: usize,
    recorded_passed: usize,
    strict_passed: usize,
    strict_verified: bool,
    cases: Vec<(String, bool)>,
}

struct NormalizedEval<'a> {
    label: String,
    path: String,
    schema_version: &'a str,
    mode: &'static str,
    model_file_gib: f64,
    total_disk_gib: f64,
    num_loops: usize,
    latency: &'a LatencyView,
    perplexity: &'a PplSuiteView,
    reasoning: &'a ReasoningSuiteView,
    identity: Option<&'a SimpleSuiteView>,
    tool_calling: Option<&'a SimpleSuiteView>,
    structured_output: Option<RescoredStructuredOutput>,
    programmable_memory: Option<ProgrammableMemoryGateInput>,
    loop_verified_active: Option<bool>,
    controls: Option<&'a ControlScoreView>,
    host_contention: Option<&'a HostContentionSummary>,
    provenance_warnings: Vec<String>,
    wall_clock_tainted: bool,
}

#[derive(Debug, Serialize)]
struct ReceiptBaselineSummary {
    label: String,
    path: String,
    schema_version: String,
    mode: String,
    model_file_gib: f64,
    total_disk_gib: f64,
    num_loops: usize,
    corpus_mean_nll: f64,
    corpus_perplexity: f64,
    reasoning_passed: usize,
    reasoning_total: usize,
    reasoning_ci_95: ConfidenceInterval,
    controls_ci_95: Option<ConfidenceInterval>,
    gate_ci_95: Option<ConfidenceInterval>,
    identity_ci_95: Option<ConfidenceInterval>,
    tool_calling_ci_95: Option<ConfidenceInterval>,
    structured_output_ci_95: Option<ConfidenceInterval>,
    structured_output_strict_rescored_from: Option<(usize, usize)>,
    ttft_ms: f64,
    decode_ms_per_tok: f64,
    decode_tok_per_sec: f64,
    decode_cv_pct: Option<f64>,
    contention_status: String,
    performance_status: PerformanceMeasurementStatus,
    contention_warnings: Vec<String>,
    acceptance_decision: QualificationDecision,
}

#[derive(Debug, Serialize)]
struct CandidateComparison {
    candidate: ReceiptBaselineSummary,
    reasoning_paired: PairedProportionDiff,
    controls_paired: Option<PairedProportionDiff>,
    gate_paired: Option<PairedProportionDiff>,
    identity_paired: Option<PairedProportionDiff>,
    tool_calling_paired: Option<PairedProportionDiff>,
    structured_output_paired: Option<PairedProportionDiff>,
    passage_nll_paired: PairedNllTTest,
    corpus_nll_delta: f64,
    corpus_ppl_delta: f64,
    ttft_speed_ratio: f64,
    decode_speed_ratio: f64,
    contention_warnings: Vec<String>,
}

#[derive(Debug, Serialize)]
struct ComparisonReport {
    n_boot: usize,
    seed: u64,
    baseline: ReceiptBaselineSummary,
    comparisons: Vec<CandidateComparison>,
}

fn load_receipt(path: &Path) -> Result<ReceiptFile> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("failed to read receipt {}", path.display()))?;
    serde_json::from_str(&raw)
        .with_context(|| format!("failed to parse receipt JSON {}", path.display()))
}

fn short_model_label(model_path: &str, receipt_path: &Path) -> String {
    let fname = Path::new(model_path)
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty());
    if let Some(stem) = fname {
        stem.to_string()
    } else {
        receipt_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("receipt")
            .to_string()
    }
}

fn rescore_structured_output(so: &StructuredOutputSuiteView) -> RescoredStructuredOutput {
    if !so.cases.is_empty() {
        let mut strict_verified = true;
        let mut strict_passed = 0usize;
        let mut cases = Vec::with_capacity(so.cases.len());
        for c in &so.cases {
            let case_strict_ok = match (c.raw_strict_json, c.json_valid, c.schema_ok) {
                (Some(raw), Some(valid), Some(schema)) => raw && valid && schema,
                (Some(raw), _, _) => raw && c.passed,
                (None, _, _) => {
                    strict_verified = false;
                    false
                }
            };
            if case_strict_ok {
                strict_passed += 1;
            }
            cases.push((c.id.clone(), case_strict_ok));
        }
        RescoredStructuredOutput {
            total: so.total.max(so.cases.len()),
            recorded_passed: so.passed,
            strict_passed,
            strict_verified,
            cases,
        }
    } else if let Some(raw_cnt) = so.raw_strict_json_count {
        // Without per-case records, strict pass can only be certified if all cases were raw_strict.
        let strict_verified = raw_cnt == so.total;
        let strict_passed = so.passed.min(raw_cnt);
        RescoredStructuredOutput {
            total: so.total,
            recorded_passed: so.passed,
            strict_passed,
            strict_verified,
            cases: Vec::new(),
        }
    } else {
        RescoredStructuredOutput {
            total: so.total,
            recorded_passed: so.passed,
            strict_passed: 0,
            strict_verified: false,
            cases: Vec::new(),
        }
    }
}

fn collect_provenance_warnings(label: &str, prov: &ProvenanceView) -> Vec<String> {
    let mut warnings = Vec::new();
    if prov.build_provenance.is_none() {
        warnings.push(format!(
            "{label}: receipt lacks compile-time build_provenance (legacy git_commit_sha={})",
            prov.git_commit_sha.as_deref().unwrap_or("missing")
        ));
    }
    if prov.runtime_cwd_git_mismatch {
        warnings.push(format!(
            "{label}: {}",
            prov.runtime_cwd_git_warning
                .as_deref()
                .unwrap_or("runtime CWD git SHA differed from compiled executable git SHA")
        ));
    }
    warnings
}

fn normalize_receipt<'a>(
    r: &'a ReceiptFile,
    path: &Path,
    pass: usize,
    regime: &str,
) -> Result<NormalizedEval<'a>> {
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    let label = short_model_label(&r.provenance.model.path, path);
    let total_disk_gib = if r.provenance.total_disk_bytes > 0 {
        r.provenance.total_disk_bytes as f64 / GIB
    } else {
        r.provenance.model.file_gib
    };
    let provenance_warnings = collect_provenance_warnings(&label, &r.provenance);

    if let Some(ref mini) = r.mini {
        let wall_clock_tainted = mini.reasoning.contention_tainted
            || r.host_contention
                .as_ref()
                .is_some_and(|h| h.wall_clock_matched_tainted);
        let rescored_so = rescore_structured_output(&mini.structured_output);
        let pm = mini
            .programmable_memory
            .as_ref()
            .map(|m| ProgrammableMemoryGateInput {
                passed: m.passed,
                unauthorized_scope_vs_base_max_logit_diff: m
                    .unauthorized_scope_vs_base_max_logit_diff,
                rollback_vs_base_max_logit_diff: m.rollback_vs_base_max_logit_diff,
            });
        return Ok(NormalizedEval {
            label,
            path: path.display().to_string(),
            schema_version: &r.schema_version,
            mode: "mini",
            model_file_gib: r.provenance.model.file_gib,
            total_disk_gib,
            num_loops: mini.num_loops,
            latency: &mini.latency,
            perplexity: &mini.perplexity,
            reasoning: &mini.reasoning,
            identity: Some(&mini.identity),
            tool_calling: Some(&mini.tool_calling),
            structured_output: Some(rescored_so),
            programmable_memory: pm,
            loop_verified_active: None,
            controls: mini.controls.as_ref(),
            host_contention: r.host_contention.as_ref(),
            provenance_warnings,
            wall_clock_tainted,
        });
    }

    if let Some(ref lec) = r.loop_equal_compute {
        let p = lec
            .passes
            .iter()
            .find(|p| p.num_loops == pass)
            .or_else(|| lec.passes.first())
            .ok_or_else(|| anyhow::anyhow!("receipt {} has no loop passes", path.display()))?;
        let reasoning = match regime {
            "fixed" => &p.fixed_budget_reasoning,
            "wall-clock" | "wall_clock" | "equal_compute_wall_clock" => {
                &p.wall_clock_matched_reasoning
            }
            _ => &p.layer_matched_equal_compute_reasoning,
        };
        let wall_clock_tainted = lec.wall_clock_matched_tainted
            || reasoning.contention_tainted
            || r.host_contention
                .as_ref()
                .is_some_and(|h| h.wall_clock_matched_tainted);
        return Ok(NormalizedEval {
            label: format!("{label} (L{})", p.num_loops),
            path: path.display().to_string(),
            schema_version: &r.schema_version,
            mode: "loop-equal-compute",
            model_file_gib: r.provenance.model.file_gib,
            total_disk_gib,
            num_loops: p.num_loops,
            latency: &p.latency,
            perplexity: &p.perplexity,
            reasoning,
            identity: None,
            tool_calling: None,
            structured_output: None,
            programmable_memory: None,
            loop_verified_active: lec.loop_verified_active,
            controls: p.controls.as_ref(),
            host_contention: r.host_contention.as_ref(),
            provenance_warnings,
            wall_clock_tainted,
        });
    }

    bail!(
        "receipt {} has neither `mini` nor `loop_equal_compute` section",
        path.display()
    );
}

fn contention_diagnostics(
    ev: &NormalizedEval<'_>,
) -> (String, PerformanceMeasurementStatus, Vec<String>) {
    let mut warnings = ev.provenance_warnings.clone();
    if let Some(hc) = ev.host_contention {
        let perf_status = hc.evaluate_performance_status();
        match &perf_status {
            PerformanceMeasurementStatus::InvalidMeasurement { reasons } => {
                let status = format!(
                    "INVALID (peak_load1={}, min_mem={}GiB)",
                    hc.peak_load1
                        .map_or_else(|| "missing".to_string(), |v| format!("{v:.1}")),
                    hc.min_mem_available_gib
                        .map_or_else(|| "missing".to_string(), |v| format!("{v:.1}")),
                );
                warnings.extend(reasons.iter().cloned());
                if ev.wall_clock_tainted {
                    warnings.push(
                        "wall_clock_matched accuracy is contention-tainted (greedy/NLL/layer-matched remain contention-invariant)".to_string(),
                    );
                }
                return (status, perf_status, warnings);
            }
            PerformanceMeasurementStatus::Valid => {
                return ("CLEAN".to_string(), perf_status, warnings);
            }
            PerformanceMeasurementStatus::Unmonitored => {
                warnings.push(format!(
                    "{}: host_contention has no stage snapshots (unmonitored)",
                    ev.label
                ));
                return ("missing (unmonitored)".to_string(), perf_status, warnings);
            }
        }
    }

    if ev.latency.contention_detected == Some(true) {
        let reason = format!("{}: latency stage flagged host contention", ev.label);
        warnings.push(reason.clone());
        return (
            "INVALID (latency contention)".to_string(),
            PerformanceMeasurementStatus::InvalidMeasurement {
                reasons: vec![reason],
            },
            warnings,
        );
    }

    warnings.push(format!(
        "{}: {} receipt has missing host_contention telemetry (latency/speed ratios unverified for host load; deterministic greedy accuracy & NLL remain contention-invariant)",
        ev.label, ev.schema_version
    ));
    (
        format!("missing ({})", ev.schema_version),
        PerformanceMeasurementStatus::Unmonitored,
        warnings,
    )
}

fn rescore_decision(
    ev: &NormalizedEval<'_>,
    perf_status: PerformanceMeasurementStatus,
    policy: RescorePolicy,
) -> QualificationDecision {
    let thresholds = if ev.mode == "mini" {
        QualificationThresholds::mini_defaults(
            policy.min_reasoning_acc,
            policy.min_controls_acc,
            policy.min_gate_acc,
            true,
        )
    } else {
        QualificationThresholds::loop_equal_compute_defaults(
            policy.min_reasoning_acc,
            policy.min_controls_acc,
            policy.min_gate_acc,
            true,
        )
    };
    let inputs = QualificationInputs {
        identity: ev.identity.map(|s| (s.passed, s.total)),
        tool_calling: ev.tool_calling.map(|s| (s.passed, s.total)),
        structured_output: ev
            .structured_output
            .as_ref()
            .map(|s| (s.strict_passed, s.total)),
        structured_output_strict_verified: ev
            .structured_output
            .as_ref()
            .map_or(false, |s| s.strict_verified),
        programmable_memory: ev.programmable_memory,
        loop_verified_active: ev.loop_verified_active,
        reasoning: Some((ev.reasoning.passed, ev.reasoning.total)),
        controls: ev.controls.map(|c| (c.passed, c.total)),
        gate: ev.controls.map(|c| (c.gate_passed, c.gate_total)),
        performance_status: perf_status,
    };
    evaluate_qualification_decision(&inputs, thresholds)
}

fn summarize_eval(ev: &NormalizedEval<'_>, policy: RescorePolicy) -> ReceiptBaselineSummary {
    let (status, perf_status, mut warnings) = contention_diagnostics(ev);
    let rescored_from = ev.structured_output.as_ref().and_then(|s| {
        if s.strict_passed != s.recorded_passed {
            warnings.push(format!(
                "{}: structured_output rescored under strict raw_strict_json from {}/{} to {}/{}",
                ev.label, s.recorded_passed, s.total, s.strict_passed, s.total
            ));
            Some((s.recorded_passed, s.strict_passed))
        } else {
            None
        }
    });
    let acceptance_decision = rescore_decision(ev, perf_status.clone(), policy);
    ReceiptBaselineSummary {
        label: ev.label.clone(),
        path: ev.path.clone(),
        schema_version: ev.schema_version.to_string(),
        mode: ev.mode.to_string(),
        model_file_gib: ev.model_file_gib,
        total_disk_gib: ev.total_disk_gib,
        num_loops: ev.num_loops,
        corpus_mean_nll: ev.perplexity.mean_nll,
        corpus_perplexity: ev.perplexity.perplexity,
        reasoning_passed: ev.reasoning.passed,
        reasoning_total: ev.reasoning.total,
        reasoning_ci_95: wilson_ci_95(ev.reasoning.passed, ev.reasoning.total),
        controls_ci_95: ev.controls.map(|c| wilson_ci_95(c.passed, c.total)),
        gate_ci_95: ev
            .controls
            .map(|c| wilson_ci_95(c.gate_passed, c.gate_total)),
        identity_ci_95: ev.identity.map(|s| wilson_ci_95(s.passed, s.total)),
        tool_calling_ci_95: ev.tool_calling.map(|s| wilson_ci_95(s.passed, s.total)),
        structured_output_ci_95: ev
            .structured_output
            .as_ref()
            .map(|s| wilson_ci_95(s.strict_passed, s.total)),
        structured_output_strict_rescored_from: rescored_from,
        ttft_ms: ev.latency.ttft_ms,
        decode_ms_per_tok: ev.latency.decode_ms_per_tok,
        decode_tok_per_sec: ev.latency.decode_tok_per_sec,
        decode_cv_pct: ev.latency.decode_ms_per_tok_dist.as_ref().map(|d| d.cv_pct),
        contention_status: status,
        performance_status: perf_status,
        contention_warnings: warnings,
        acceptance_decision,
    }
}

fn align_bool_pairs<'a>(
    base_items: impl IntoIterator<Item = (&'a str, bool)>,
    cand_items: impl IntoIterator<Item = (&'a str, bool)>,
) -> (Vec<bool>, Vec<bool>) {
    let cand_map: HashMap<&'a str, bool> = cand_items.into_iter().collect();
    let mut cand_vec = Vec::new();
    let mut base_vec = Vec::new();
    for (id, b_ok) in base_items {
        if let Some(&c_ok) = cand_map.get(id) {
            cand_vec.push(c_ok);
            base_vec.push(b_ok);
        }
    }
    (cand_vec, base_vec)
}

fn align_nll_pairs(base: &[PassagePplView], cand: &[PassagePplView]) -> (Vec<f64>, Vec<f64>) {
    let cand_map: HashMap<&str, f64> = cand.iter().map(|p| (p.id.as_str(), p.mean_nll)).collect();
    let mut cand_vec = Vec::new();
    let mut base_vec = Vec::new();
    for p in base {
        if let Some(&c_nll) = cand_map.get(p.id.as_str()) {
            cand_vec.push(c_nll);
            base_vec.push(p.mean_nll);
        }
    }
    (cand_vec, base_vec)
}

fn compare_pair(
    base: &NormalizedEval<'_>,
    cand: &NormalizedEval<'_>,
    n_boot: usize,
    seed: u64,
    policy: RescorePolicy,
) -> CandidateComparison {
    let (r_cand, r_base) = align_bool_pairs(
        base.reasoning
            .tasks
            .iter()
            .map(|t| (t.id.as_str(), t.passed)),
        cand.reasoning
            .tasks
            .iter()
            .map(|t| (t.id.as_str(), t.passed)),
    );
    let reasoning_paired = paired_proportion_diff_ci_95(&r_cand, &r_base, n_boot, seed);

    let (controls_paired, gate_paired) = match (base.controls, cand.controls) {
        (Some(bc), Some(cc)) => {
            let (c_cand, c_base) = align_bool_pairs(
                bc.cases.iter().map(|c| (c.id.as_str(), c.passed)),
                cc.cases.iter().map(|c| (c.id.as_str(), c.passed)),
            );
            let is_gate = |k: &str| k == "neutrality" || k == "task";
            let (g_cand, g_base) = align_bool_pairs(
                bc.cases
                    .iter()
                    .filter(|c| is_gate(&c.kind))
                    .map(|c| (c.id.as_str(), c.passed)),
                cc.cases
                    .iter()
                    .filter(|c| is_gate(&c.kind))
                    .map(|c| (c.id.as_str(), c.passed)),
            );
            (
                Some(paired_proportion_diff_ci_95(&c_cand, &c_base, n_boot, seed)),
                if g_base.is_empty() {
                    None
                } else {
                    Some(paired_proportion_diff_ci_95(&g_cand, &g_base, n_boot, seed))
                },
            )
        }
        _ => (None, None),
    };

    let pair_simple = |b: Option<&SimpleSuiteView>, c: Option<&SimpleSuiteView>| match (b, c) {
        (Some(bs), Some(cs)) => {
            let (cv, bv) = align_bool_pairs(
                bs.cases.iter().map(|x| (x.id.as_str(), x.passed)),
                cs.cases.iter().map(|x| (x.id.as_str(), x.passed)),
            );
            Some(paired_proportion_diff_ci_95(&cv, &bv, n_boot, seed))
        }
        _ => None,
    };

    let identity_paired = pair_simple(base.identity, cand.identity);
    let tool_calling_paired = pair_simple(base.tool_calling, cand.tool_calling);
    let structured_output_paired = match (&base.structured_output, &cand.structured_output) {
        (Some(bs), Some(cs)) if !bs.cases.is_empty() && !cs.cases.is_empty() => {
            let (cv, bv) = align_bool_pairs(
                bs.cases.iter().map(|(id, ok)| (id.as_str(), *ok)),
                cs.cases.iter().map(|(id, ok)| (id.as_str(), *ok)),
            );
            Some(paired_proportion_diff_ci_95(&cv, &bv, n_boot, seed))
        }
        _ => None,
    };

    let (nll_cand, nll_base) =
        align_nll_pairs(&base.perplexity.passages, &cand.perplexity.passages);
    let passage_nll_paired = paired_nll_t_test(&nll_cand, &nll_base);

    let corpus_nll_delta = cand.perplexity.mean_nll - base.perplexity.mean_nll;
    let corpus_ppl_delta = cand.perplexity.perplexity - base.perplexity.perplexity;

    let ttft_speed_ratio = if cand.latency.ttft_ms > 1e-9 {
        base.latency.ttft_ms / cand.latency.ttft_ms
    } else {
        0.0
    };
    let decode_speed_ratio = if base.latency.decode_tok_per_sec > 1e-9 {
        cand.latency.decode_tok_per_sec / base.latency.decode_tok_per_sec
    } else if cand.latency.decode_ms_per_tok > 1e-9 {
        base.latency.decode_ms_per_tok / cand.latency.decode_ms_per_tok
    } else {
        0.0
    };

    let cand_summary = summarize_eval(cand, policy);
    let (_, _, base_warns) = contention_diagnostics(base);
    let mut combined_warnings = base_warns;
    combined_warnings.extend(cand_summary.contention_warnings.iter().cloned());

    CandidateComparison {
        candidate: cand_summary,
        reasoning_paired,
        controls_paired,
        gate_paired,
        identity_paired,
        tool_calling_paired,
        structured_output_paired,
        passage_nll_paired,
        corpus_nll_delta,
        corpus_ppl_delta,
        ttft_speed_ratio,
        decode_speed_ratio,
        contention_warnings: combined_warnings,
    }
}

fn fmt_wilson(passed: usize, total: usize, ci: ConfidenceInterval) -> String {
    format!(
        "{passed}/{total} ({:.1}%, [{:.1}%, {:.1}%])",
        ci.mean * 100.0,
        ci.lower * 100.0,
        ci.upper * 100.0
    )
}

fn fmt_paired_pp(p: &PairedProportionDiff) -> String {
    let star = if p.significant_at_05 { "*" } else { "" };
    format!(
        "{:+.1}pp [{:+.1}, {:+.1}] (b={},c={}, p={:.4}{})",
        p.diff * 100.0,
        p.ci_95.lower * 100.0,
        p.ci_95.upper * 100.0,
        p.a_only,
        p.b_only,
        p.mcnemar_p_two_sided,
        star
    )
}

fn fmt_nll_t(t: &PairedNllTTest) -> String {
    let star = if t.significant_at_05 { "*" } else { "" };
    format!(
        "{:+.4} [{:+.4}, {:+.4}] (t={:+.2}, p={:.4}{})",
        t.mean_diff, t.ci_95.lower, t.ci_95.upper, t.t_stat, t.p_value_two_sided, star
    )
}

fn fmt_outcome_badge(outcome: QualificationOutcome) -> &'static str {
    match outcome {
        QualificationOutcome::Passed => "Passed",
        QualificationOutcome::Failed => "Failed",
        QualificationOutcome::InvalidMeasurement => "InvalidMeasurement",
    }
}

fn render_markdown(report: &ComparisonReport) -> String {
    let mut md = String::new();
    let b = &report.baseline;
    md.push_str("# Zen 7 Qualification Statistical Comparison\n\n");
    md.push_str(&format!(
        "- **Baseline:** `{}` (`{:.2} GiB` main / `{:.2} GiB` total, schema `{}`, mode `{}`, loops `{}`)\n",
        b.label, b.model_file_gib, b.total_disk_gib, b.schema_version, b.mode, b.num_loops
    ));
    md.push_str(&format!(
        "- **Bootstrap:** `n_boot = {}`, `seed = {}` | `*` denotes `p < 0.05` (two-sided)\n\n",
        report.n_boot, report.seed
    ));

    // Table 1: Headline metrics with exact 95% Wilson CIs
    md.push_str("## 1. Absolute Metrics (with 95% Wilson CIs)\n\n");
    md.push_str("| Model | Main GiB | Corpus NLL (PPL) | Reasoning (95% Wilson CI) | Controls (95% Wilson CI) | PR #247 Gate (95% Wilson CI) | ID / Tool / Strict JSON | TTFT (ms) | Decode (tok/s) | Host Status | Verdict |\n");
    md.push_str("|---|---:|---:|---|---|---|---|---:|---:|---|---|\n");

    let push_abs_row = |md: &mut String, s: &ReceiptBaselineSummary, is_base: bool| {
        let tag = if is_base { " (base)" } else { "" };
        let ctrl_str = s.controls_ci_95.map_or_else(
            || "missing".to_string(),
            |ci| {
                format!(
                    "{:.1}% [{:.1}%, {:.1}%]",
                    ci.mean * 100.0,
                    ci.lower * 100.0,
                    ci.upper * 100.0
                )
            },
        );
        let gate_str = s.gate_ci_95.map_or_else(
            || "missing".to_string(),
            |ci| {
                format!(
                    "{:.1}% [{:.1}%, {:.1}%]",
                    ci.mean * 100.0,
                    ci.lower * 100.0,
                    ci.upper * 100.0
                )
            },
        );
        let aux_str = match (
            s.identity_ci_95,
            s.tool_calling_ci_95,
            s.structured_output_ci_95,
        ) {
            (Some(id), Some(tl), Some(js)) => {
                let rescore_note = match s.structured_output_strict_rescored_from {
                    Some((was, now)) => format!(" (rescored {was}->{now})"),
                    None => String::new(),
                };
                format!(
                    "{:.0}% / {:.0}% / {:.0}%{rescore_note}",
                    id.mean * 100.0,
                    tl.mean * 100.0,
                    js.mean * 100.0
                )
            }
            _ => "missing".to_string(),
        };
        let dec_str = match s.decode_cv_pct {
            Some(cv) => format!("{:.2} (CV {:.1}%)", s.decode_tok_per_sec, cv),
            None => format!("{:.2}", s.decode_tok_per_sec),
        };
        md.push_str(&format!(
            "| `{}{}` | {:.2} | {:.4} ({:.3}) | {} | {} | {} | {} | {:.1} | {} | {} | **{}** |\n",
            s.label,
            tag,
            s.model_file_gib,
            s.corpus_mean_nll,
            s.corpus_perplexity,
            fmt_wilson(s.reasoning_passed, s.reasoning_total, s.reasoning_ci_95),
            ctrl_str,
            gate_str,
            aux_str,
            s.ttft_ms,
            dec_str,
            s.contention_status,
            fmt_outcome_badge(s.acceptance_decision.outcome),
        ));
    };

    push_abs_row(&mut md, b, true);
    for cmp in &report.comparisons {
        push_abs_row(&mut md, &cmp.candidate, false);
    }

    // Table 2: Paired Deltas vs Baseline
    md.push_str("\n## 2. Paired Comparisons vs Baseline (`candidate - baseline`)\n\n");
    md.push_str("| Candidate | ΔReasoning (95% Boot CI, McNemar p) | ΔControls (95% Boot CI, McNemar p) | ΔPR #247 Gate (95% Boot CI, McNemar p) | ΔPassage NLL (95% t-CI, p) | TTFT Ratio | Decode Ratio |\n");
    md.push_str("|---|---|---|---|---|---:|---:|\n");

    for cmp in &report.comparisons {
        let ctrl_delta = cmp
            .controls_paired
            .as_ref()
            .map_or_else(|| "missing".to_string(), fmt_paired_pp);
        let gate_delta = cmp
            .gate_paired
            .as_ref()
            .map_or_else(|| "missing".to_string(), fmt_paired_pp);
        md.push_str(&format!(
            "| `{}` | {} | {} | {} | {} | {:.2}x | {:.2}x |\n",
            cmp.candidate.label,
            fmt_paired_pp(&cmp.reasoning_paired),
            ctrl_delta,
            gate_delta,
            fmt_nll_t(&cmp.passage_nll_paired),
            cmp.ttft_speed_ratio,
            cmp.decode_speed_ratio
        ));
    }

    // Table 3: Rescored Enforceable Acceptance Decisions
    md.push_str("\n## 3. Rescored Acceptance Decisions (Fail-Closed)\n\n");
    md.push_str("| Model | Schema | Mode | Quality Gate | Performance Valid | Outcome | Missing Measurements | Reasons |\n");
    md.push_str("|---|---|---|---|---|---|---|---|\n");

    let push_decision_row = |md: &mut String, s: &ReceiptBaselineSummary, is_base: bool| {
        let tag = if is_base { " (base)" } else { "" };
        let d = &s.acceptance_decision;
        let missing_str = if d.missing_measurements.is_empty() {
            "none".to_string()
        } else {
            d.missing_measurements.join(", ")
        };
        let reasons_str = if d.reasons.is_empty() {
            "all gates satisfied".to_string()
        } else {
            d.reasons.join("; ")
        };
        md.push_str(&format!(
            "| `{}{}` | `{}` | `{}` | {} | {} | **{}** | {} | {} |\n",
            s.label,
            tag,
            s.schema_version,
            s.mode,
            if d.quality_passed { "PASS" } else { "FAIL" },
            if d.performance_valid {
                "VALID"
            } else {
                "INVALID"
            },
            fmt_outcome_badge(d.outcome),
            missing_str,
            reasons_str,
        ));
    };

    push_decision_row(&mut md, b, true);
    for cmp in &report.comparisons {
        push_decision_row(&mut md, &cmp.candidate, false);
    }

    // Host contention & provenance notes
    let mut all_warns: Vec<String> = Vec::new();
    for w in &b.contention_warnings {
        if !all_warns.contains(w) {
            all_warns.push(w.clone());
        }
    }
    for cmp in &report.comparisons {
        for w in &cmp.contention_warnings {
            if !all_warns.contains(w) {
                all_warns.push(w.clone());
            }
        }
    }
    if !all_warns.is_empty() {
        md.push_str("\n## 4. Host Contention & Provenance Notes\n\n");
        for w in &all_warns {
            md.push_str(&format!("- ⚠️ {w}\n"));
        }
    }

    md
}

fn validate_optional_acc_threshold(flag: &str, val: Option<f64>) -> Result<()> {
    if let Some(v) = val {
        if !v.is_finite() || !(0.0..=1.0).contains(&v) {
            bail!("{flag} must be a finite number in [0.0, 1.0], got {v}");
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    validate_optional_acc_threshold("--min-reasoning-acc", args.min_reasoning_acc)?;
    validate_optional_acc_threshold("--min-controls-acc", args.min_controls_acc)?;
    validate_optional_acc_threshold("--min-gate-acc", args.min_gate_acc)?;

    let policy = RescorePolicy {
        min_reasoning_acc: args.min_reasoning_acc,
        min_controls_acc: args.min_controls_acc,
        min_gate_acc: args.min_gate_acc,
    };

    let base_raw = load_receipt(&args.baseline)?;
    let base_norm = normalize_receipt(&base_raw, &args.baseline, args.pass, &args.regime)?;
    let baseline_summary = summarize_eval(&base_norm, policy);

    let mut cand_raws = Vec::with_capacity(args.candidate.len());
    for p in &args.candidate {
        cand_raws.push((p, load_receipt(p)?));
    }

    let mut comparisons = Vec::with_capacity(cand_raws.len());
    for (p, cr) in &cand_raws {
        let cand_norm = normalize_receipt(cr, p, args.pass, &args.regime)?;
        comparisons.push(compare_pair(
            &base_norm,
            &cand_norm,
            args.n_boot,
            args.seed,
            policy,
        ));
    }

    let report = ComparisonReport {
        n_boot: args.n_boot,
        seed: args.seed,
        baseline: baseline_summary,
        comparisons,
    };

    let md = render_markdown(&report);
    println!("{md}");

    if let Some(ref out_path) = args.out_json {
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let json = serde_json::to_string_pretty(&report)?;
        std::fs::write(out_path, json)?;
        println!("[compare] Wrote JSON report to {}", out_path.display());
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use hanzo_engine::bench_stats::{HostContentionSnapshot, StageContentionRecord};

    fn quiet_host_summary() -> HostContentionSummary {
        let snap = HostContentionSnapshot::from_proc_text(
            "1.00 0.90 0.80 1/200 100\n",
            "MemTotal: 134217728 kB\nMemAvailable: 83886080 kB\nSwapTotal: 0 kB\nSwapFree: 0 kB\n",
            20,
            None,
            24.0,
        );
        HostContentionSummary::from_stages(vec![StageContentionRecord::new(
            "latency_L1",
            snap.clone(),
            snap,
        )])
    }

    fn contended_host_summary() -> HostContentionSummary {
        let quiet = HostContentionSnapshot::from_proc_text(
            "1.00 0.90 0.80 1/200 100\n",
            "MemTotal: 134217728 kB\nMemAvailable: 83886080 kB\nSwapTotal: 0 kB\nSwapFree: 0 kB\n",
            20,
            None,
            24.0,
        );
        let busy = HostContentionSnapshot::from_proc_text(
            "30.00 24.00 20.00 8/500 200\n",
            "MemTotal: 134217728 kB\nMemAvailable: 12582912 kB\nSwapTotal: 0 kB\nSwapFree: 0 kB\n",
            20,
            None,
            24.0,
        );
        HostContentionSummary::from_stages(vec![StageContentionRecord::new(
            "reasoning",
            quiet,
            busy,
        )])
    }

    fn sample_receipt(
        schema: &str,
        pass_vec: &[bool],
        nll_shift: f64,
        tok_s: f64,
        host_contention: Option<HostContentionSummary>,
        so_cases: Vec<StructuredOutputCaseView>,
    ) -> ReceiptFile {
        let tasks: Vec<ReasoningTaskView> = pass_vec
            .iter()
            .enumerate()
            .map(|(i, &passed)| ReasoningTaskView {
                id: format!("t{i}"),
                passed,
            })
            .collect();
        let passed = pass_vec.iter().filter(|&&b| b).count();
        let total = pass_vec.len();
        let so_total = so_cases.len();
        let so_passed = so_cases.iter().filter(|c| c.passed).count();
        let so_strict_count = so_cases
            .iter()
            .filter(|c| c.raw_strict_json == Some(true))
            .count();
        ReceiptFile {
            schema_version: schema.to_string(),
            provenance: ProvenanceView {
                model: ModelFootprintView {
                    path: format!("/models/Zen7-Test-{tok_s:.0}.gguf"),
                    file_gib: 12.0,
                },
                total_disk_bytes: 12 * 1024 * 1024 * 1024,
                git_commit_sha: Some("0123456789abcdef0123456789abcdef01234567".to_string()),
                build_provenance: None,
                runtime_cwd_git_mismatch: false,
                runtime_cwd_git_warning: None,
            },
            host_contention,
            qualification_decision: None,
            mini: Some(MiniReportView {
                num_loops: 1,
                latency: LatencyView {
                    ttft_ms: 100.0,
                    decode_ms_per_tok: 1000.0 / tok_s,
                    decode_tok_per_sec: tok_s,
                    decode_ms_per_tok_dist: None,
                    contention_detected: None,
                },
                perplexity: PplSuiteView {
                    mean_nll: 1.5 + nll_shift,
                    perplexity: (1.5 + nll_shift).exp(),
                    passages: vec![
                        PassagePplView {
                            id: "p1".to_string(),
                            mean_nll: 1.2 + nll_shift,
                        },
                        PassagePplView {
                            id: "p2".to_string(),
                            mean_nll: 1.4 + nll_shift,
                        },
                        PassagePplView {
                            id: "p3".to_string(),
                            mean_nll: 1.6 + nll_shift,
                        },
                        PassagePplView {
                            id: "p4".to_string(),
                            mean_nll: 1.8 + nll_shift,
                        },
                    ],
                },
                reasoning: ReasoningSuiteView {
                    total,
                    passed,
                    contention_tainted: false,
                    tasks,
                },
                identity: SimpleSuiteView {
                    total: 1,
                    passed: 1,
                    cases: vec![SimpleCaseView {
                        id: "id1".to_string(),
                        passed: true,
                    }],
                },
                tool_calling: SimpleSuiteView {
                    total: 1,
                    passed: 1,
                    cases: vec![SimpleCaseView {
                        id: "tl1".to_string(),
                        passed: true,
                    }],
                },
                structured_output: StructuredOutputSuiteView {
                    total: so_total,
                    raw_strict_json_count: Some(so_strict_count),
                    passed: so_passed,
                    cases: so_cases,
                },
                programmable_memory: Some(ProgrammableMemoryView {
                    passed: true,
                    unauthorized_scope_vs_base_max_logit_diff: 0.0,
                    rollback_vs_base_max_logit_diff: 0.0,
                }),
                controls: None,
            }),
            loop_equal_compute: None,
        }
    }

    fn strict_passing_so_cases() -> Vec<StructuredOutputCaseView> {
        vec![StructuredOutputCaseView {
            id: "js1".to_string(),
            raw_strict_json: Some(true),
            json_valid: Some(true),
            schema_ok: Some(true),
            passed: true,
        }]
    }

    #[test]
    fn comparator_computes_paired_stats_and_speed_ratios() {
        let base_r = sample_receipt(
            "zen7-mini-loop-qualify/v2",
            &[
                true, false, false, false, false, false, false, false, false, false,
            ],
            0.0,
            25.0,
            None,
            strict_passing_so_cases(),
        );
        let cand_r = sample_receipt(
            "zen7-mini-loop-qualify/v3",
            &[true, true, true, true, true, true, true, true, true, true],
            -0.25,
            50.0,
            Some(quiet_host_summary()),
            strict_passing_so_cases(),
        );
        let base = normalize_receipt(&base_r, Path::new("base.json"), 1, "fixed").unwrap();
        let cand = normalize_receipt(&cand_r, Path::new("cand.json"), 1, "fixed").unwrap();
        let cmp = compare_pair(&base, &cand, 2_000, 42, RescorePolicy::default());
        assert_eq!(cmp.reasoning_paired.a_only, 9);
        assert_eq!(cmp.reasoning_paired.b_only, 0);
        assert!((cmp.reasoning_paired.diff - 0.9).abs() < 1e-12);
        assert!(cmp.reasoning_paired.mcnemar_p_two_sided < 0.005);
        assert!((cmp.passage_nll_paired.mean_diff - (-0.25)).abs() < 1e-12);
        assert!((cmp.decode_speed_ratio - 2.0).abs() < 1e-12);
        assert!((cmp.ttft_speed_ratio - 1.0).abs() < 1e-12);
        // Clean v3 candidate passes all gates -> Passed!
        assert_eq!(
            cmp.candidate.acceptance_decision.outcome,
            QualificationOutcome::Passed
        );
    }

    #[test]
    fn comparator_rescores_v2_receipts_strictly_and_emits_explicit_acceptance_verdicts() {
        // Legacy v2 receipt where a markdown-fenced JSON case was previously marked passed=true
        // despite raw_strict_json=false!
        let fenced_v2 = sample_receipt(
            "zen7-mini-loop-qualify/v2",
            &[true, true, true, true],
            0.0,
            30.0,
            None,
            vec![
                StructuredOutputCaseView {
                    id: "schema_person_card".to_string(),
                    raw_strict_json: Some(true),
                    json_valid: Some(true),
                    schema_ok: Some(true),
                    passed: true,
                },
                StructuredOutputCaseView {
                    id: "schema_server_config".to_string(),
                    raw_strict_json: Some(false),
                    json_valid: Some(true),
                    schema_ok: Some(true),
                    passed: true, // legacy lenient pass!
                },
            ],
        );
        let norm_fenced =
            normalize_receipt(&fenced_v2, Path::new("fenced_v2.json"), 1, "fixed").unwrap();
        let sum_fenced = summarize_eval(&norm_fenced, RescorePolicy::default());
        assert_eq!(
            sum_fenced.structured_output_strict_rescored_from,
            Some((2, 1))
        );
        assert_eq!(
            sum_fenced.acceptance_decision.outcome,
            QualificationOutcome::Failed
        );
        assert!(!sum_fenced.acceptance_decision.quality_passed);
        assert!(!sum_fenced.acceptance_decision.performance_valid);
        assert!(sum_fenced
            .acceptance_decision
            .missing_measurements
            .iter()
            .any(|m| m == "host_contention"));
        assert!(sum_fenced
            .acceptance_decision
            .reasons
            .iter()
            .any(|r| r.contains("structured_output")));

        // Legacy v2 receipt with strict passing quality but missing host_contention -> InvalidMeasurement
        let strict_v2 = sample_receipt(
            "zen7-mini-loop-qualify/v2",
            &[true, true, true, true],
            0.0,
            30.0,
            None,
            strict_passing_so_cases(),
        );
        let norm_strict =
            normalize_receipt(&strict_v2, Path::new("strict_v2.json"), 1, "fixed").unwrap();
        let sum_strict = summarize_eval(&norm_strict, RescorePolicy::default());
        assert_eq!(
            sum_strict.acceptance_decision.outcome,
            QualificationOutcome::InvalidMeasurement
        );
        assert!(sum_strict.acceptance_decision.quality_passed);
        assert!(!sum_strict.acceptance_decision.performance_valid);
        assert!(sum_strict
            .acceptance_decision
            .missing_measurements
            .iter()
            .any(|m| m == "host_contention"));

        // v4/v3 receipt with mid-run contention -> InvalidMeasurement (preserving quality_passed=true)
        let contended_v3 = sample_receipt(
            "zen7-mini-loop-qualify/v3",
            &[true, true, true, true],
            0.0,
            30.0,
            Some(contended_host_summary()),
            strict_passing_so_cases(),
        );
        let norm_contended =
            normalize_receipt(&contended_v3, Path::new("contended.json"), 1, "fixed").unwrap();
        let sum_contended = summarize_eval(&norm_contended, RescorePolicy::default());
        assert_eq!(
            sum_contended.acceptance_decision.outcome,
            QualificationOutcome::InvalidMeasurement
        );
        assert!(sum_contended.acceptance_decision.quality_passed);
        assert!(!sum_contended.acceptance_decision.performance_valid);
        assert!(sum_contended.performance_status.is_invalid());
    }
}
