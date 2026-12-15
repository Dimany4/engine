//! Pure-CPU statistical comparator for Zen 7 qualification receipts (`v2` and `v3`).
//!
//! Compares one or more `--candidate` receipts against a `--baseline` receipt using exact paired
//! statistical methods from [`hanzo_engine::bench_stats`]:
//! - Exact 95% Wilson CIs on every accuracy section (reasoning, controls, PR #247 gate, identity,
//!   tool calling, structured output).
//! - Exact two-sided McNemar binomial p-values + deterministic paired bootstrap 95% CIs on paired
//!   accuracy deltas (`candidate - baseline`) aligned by task/case `id`.
//! - Paired Student's t-test and 95% CI on per-passage NLL deltas (`candidate - baseline`).
//! - TTFT & decode throughput speed ratios with explicit host-contention warnings.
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
    paired_nll_t_test, paired_proportion_diff_ci_95, wilson_ci_95, ConfidenceInterval,
    HostContentionSummary, LatencyDistribution, PairedNllTTest, PairedProportionDiff,
};
use serde::{Deserialize, Serialize};

#[derive(Parser, Debug)]
#[command(name = "zen7_compare_receipts")]
struct Args {
    /// Baseline qualification receipt JSON (`zen7-mini-loop-qualify/v2` or `v3`).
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

    /// Optional output path to write the full structured JSON statistical comparison.
    #[arg(long)]
    out_json: Option<PathBuf>,
}

// --- Deserialization schema compatible with both v2 and v3 receipts ---

#[derive(Debug, Deserialize)]
struct ReceiptFile {
    schema_version: String,
    provenance: ProvenanceView,
    #[serde(default)]
    host_contention: Option<HostContentionSummary>,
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
    structured_output: SimpleSuiteView,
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
    passes: Vec<LoopPassView>,
}

// --- Extracted normalized snapshot for comparison ---

struct NormalizedEval<'a> {
    label: String,
    path: String,
    schema_version: &'a str,
    model_file_gib: f64,
    total_disk_gib: f64,
    num_loops: usize,
    latency: &'a LatencyView,
    perplexity: &'a PplSuiteView,
    reasoning: &'a ReasoningSuiteView,
    identity: Option<&'a SimpleSuiteView>,
    tool_calling: Option<&'a SimpleSuiteView>,
    structured_output: Option<&'a SimpleSuiteView>,
    controls: Option<&'a ControlScoreView>,
    host_contention: Option<&'a HostContentionSummary>,
    wall_clock_tainted: bool,
}

#[derive(Debug, Serialize)]
struct ReceiptBaselineSummary {
    label: String,
    path: String,
    schema_version: String,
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
    ttft_ms: f64,
    decode_ms_per_tok: f64,
    decode_tok_per_sec: f64,
    decode_cv_pct: Option<f64>,
    contention_status: String,
    contention_warnings: Vec<String>,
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

    if let Some(ref mini) = r.mini {
        let wall_clock_tainted = mini.reasoning.contention_tainted
            || r.host_contention
                .as_ref()
                .is_some_and(|h| h.wall_clock_matched_tainted);
        return Ok(NormalizedEval {
            label,
            path: path.display().to_string(),
            schema_version: &r.schema_version,
            model_file_gib: r.provenance.model.file_gib,
            total_disk_gib,
            num_loops: mini.num_loops,
            latency: &mini.latency,
            perplexity: &mini.perplexity,
            reasoning: &mini.reasoning,
            identity: Some(&mini.identity),
            tool_calling: Some(&mini.tool_calling),
            structured_output: Some(&mini.structured_output),
            controls: mini.controls.as_ref(),
            host_contention: r.host_contention.as_ref(),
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
            model_file_gib: r.provenance.model.file_gib,
            total_disk_gib,
            num_loops: p.num_loops,
            latency: &p.latency,
            perplexity: &p.perplexity,
            reasoning,
            identity: None,
            tool_calling: None,
            structured_output: None,
            controls: p.controls.as_ref(),
            host_contention: r.host_contention.as_ref(),
            wall_clock_tainted,
        });
    }

    bail!(
        "receipt {} has neither `mini` nor `loop_equal_compute` section",
        path.display()
    );
}

fn contention_diagnostics(ev: &NormalizedEval<'_>) -> (String, Vec<String>) {
    let mut warnings = Vec::new();
    if let Some(hc) = ev.host_contention {
        if hc.any_contention_detected {
            let status = format!(
                "CONTENTION (peak_load1={}, min_mem={}GiB)",
                hc.peak_load1
                    .map_or_else(|| "n/a".to_string(), |v| format!("{v:.1}")),
                hc.min_mem_available_gib
                    .map_or_else(|| "n/a".to_string(), |v| format!("{v:.1}")),
            );
            warnings.extend(hc.warnings.iter().cloned());
            if ev.wall_clock_tainted {
                warnings.push(
                    "wall_clock_matched accuracy is contention-tainted (greedy/NLL/layer-matched remain contention-invariant)".to_string(),
                );
            }
            return (status, warnings);
        }
        return ("CLEAN".to_string(), warnings);
    }

    if ev.latency.contention_detected == Some(true) {
        warnings.push("latency stage flagged host contention".to_string());
        return ("CONTENTION".to_string(), warnings);
    }

    warnings.push(format!(
        "{}: {} receipt has no host_contention telemetry (latency/speed ratios unverified for host load; deterministic greedy accuracy & NLL remain contention-invariant)",
        ev.label, ev.schema_version
    ));
    ("unmonitored (v2)".to_string(), warnings)
}

fn summarize_eval(ev: &NormalizedEval<'_>) -> ReceiptBaselineSummary {
    let (status, warnings) = contention_diagnostics(ev);
    ReceiptBaselineSummary {
        label: ev.label.clone(),
        path: ev.path.clone(),
        schema_version: ev.schema_version.to_string(),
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
            .map(|s| wilson_ci_95(s.passed, s.total)),
        ttft_ms: ev.latency.ttft_ms,
        decode_ms_per_tok: ev.latency.decode_ms_per_tok,
        decode_tok_per_sec: ev.latency.decode_tok_per_sec,
        decode_cv_pct: ev
            .latency
            .decode_ms_per_tok_dist
            .as_ref()
            .map(|d| d.cv_pct),
        contention_status: status,
        contention_warnings: warnings,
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
    let structured_output_paired = pair_simple(base.structured_output, cand.structured_output);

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

    let cand_summary = summarize_eval(cand);
    let (_, base_warns) = contention_diagnostics(base);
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
        t.mean_diff,
        t.ci_95.lower,
        t.ci_95.upper,
        t.t_stat,
        t.p_value_two_sided,
        star
    )
}

fn render_markdown(report: &ComparisonReport) -> String {
    let mut md = String::new();
    let b = &report.baseline;
    md.push_str("# Zen 7 Qualification Statistical Comparison\n\n");
    md.push_str(&format!(
        "- **Baseline:** `{}` (`{:.2} GiB` main / `{:.2} GiB` total, schema `{}`, loops `{}`)\n",
        b.label, b.model_file_gib, b.total_disk_gib, b.schema_version, b.num_loops
    ));
    md.push_str(&format!(
        "- **Bootstrap:** `n_boot = {}`, `seed = {}` | `*` denotes `p < 0.05` (two-sided)\n\n",
        report.n_boot, report.seed
    ));

    // Table 1: Headline metrics with exact 95% Wilson CIs
    md.push_str("## 1. Absolute Metrics (with 95% Wilson CIs)\n\n");
    md.push_str("| Model | Main GiB | Corpus NLL (PPL) | Reasoning (95% Wilson CI) | Controls (95% Wilson CI) | PR #247 Gate (95% Wilson CI) | ID / Tool / JSON | TTFT (ms) | Decode (tok/s) | Host Status |\n");
    md.push_str("|---|---:|---:|---|---|---|---|---:|---:|---|\n");

    let push_abs_row = |md: &mut String, s: &ReceiptBaselineSummary, is_base: bool| {
        let tag = if is_base { " (base)" } else { "" };
        let ctrl_str = s
            .controls_ci_95
            .map_or_else(|| "n/a".to_string(), |ci| {
                format!(
                    "{:.1}% [{:.1}%, {:.1}%]",
                    ci.mean * 100.0,
                    ci.lower * 100.0,
                    ci.upper * 100.0
                )
            });
        let gate_str = s
            .gate_ci_95
            .map_or_else(|| "n/a".to_string(), |ci| {
                format!(
                    "{:.1}% [{:.1}%, {:.1}%]",
                    ci.mean * 100.0,
                    ci.lower * 100.0,
                    ci.upper * 100.0
                )
            });
        let aux_str = match (
            s.identity_ci_95,
            s.tool_calling_ci_95,
            s.structured_output_ci_95,
        ) {
            (Some(id), Some(tl), Some(js)) => format!(
                "{:.0}% / {:.0}% / {:.0}%",
                id.mean * 100.0,
                tl.mean * 100.0,
                js.mean * 100.0
            ),
            _ => "n/a".to_string(),
        };
        let dec_str = match s.decode_cv_pct {
            Some(cv) => format!("{:.2} (CV {:.1}%)", s.decode_tok_per_sec, cv),
            None => format!("{:.2}", s.decode_tok_per_sec),
        };
        md.push_str(&format!(
            "| `{}{}` | {:.2} | {:.4} ({:.3}) | {} | {} | {} | {} | {:.1} | {} | {} |\n",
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
            s.contention_status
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
            .map_or_else(|| "n/a".to_string(), fmt_paired_pp);
        let gate_delta = cmp
            .gate_paired
            .as_ref()
            .map_or_else(|| "n/a".to_string(), fmt_paired_pp);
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

    // Host contention warnings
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
        md.push_str("\n## 3. Host Contention & Provenance Notes\n\n");
        for w in &all_warns {
            md.push_str(&format!("- ⚠️ {w}\n"));
        }
    }

    md
}

fn main() -> Result<()> {
    let args = Args::parse();
    let base_raw = load_receipt(&args.baseline)?;
    let base_norm = normalize_receipt(&base_raw, &args.baseline, args.pass, &args.regime)?;
    let baseline_summary = summarize_eval(&base_norm);

    let mut cand_raws = Vec::with_capacity(args.candidate.len());
    for p in &args.candidate {
        cand_raws.push((p, load_receipt(p)?));
    }

    let mut comparisons = Vec::with_capacity(cand_raws.len());
    for (p, cr) in &cand_raws {
        let cand_norm = normalize_receipt(cr, p, args.pass, &args.regime)?;
        comparisons.push(compare_pair(&base_norm, &cand_norm, args.n_boot, args.seed));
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

    fn sample_receipt(schema: &str, pass_vec: &[bool], nll_shift: f64, tok_s: f64) -> ReceiptFile {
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
        ReceiptFile {
            schema_version: schema.to_string(),
            provenance: ProvenanceView {
                model: ModelFootprintView {
                    path: format!("/models/Zen7-Test-{tok_s:.0}.gguf"),
                    file_gib: 12.0,
                },
                total_disk_bytes: 12 * 1024 * 1024 * 1024,
            },
            host_contention: None,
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
                structured_output: SimpleSuiteView {
                    total: 1,
                    passed: 1,
                    cases: vec![SimpleCaseView {
                        id: "js1".to_string(),
                        passed: true,
                    }],
                },
                controls: None,
            }),
            loop_equal_compute: None,
        }
    }

    #[test]
    fn comparator_computes_paired_stats_and_speed_ratios() {
        let base_r = sample_receipt(
            "zen7-mini-loop-qualify/v2",
            &[true, false, false, false, false, false, false, false, false, false],
            0.0,
            25.0,
        );
        let cand_r = sample_receipt(
            "zen7-mini-loop-qualify/v3",
            &[true, true, true, true, true, true, true, true, true, true],
            -0.25,
            50.0,
        );
        let base = normalize_receipt(&base_r, Path::new("base.json"), 1, "fixed").unwrap();
        let cand = normalize_receipt(&cand_r, Path::new("cand.json"), 1, "fixed").unwrap();
        let cmp = compare_pair(&base, &cand, 2_000, 42);
        assert_eq!(cmp.reasoning_paired.a_only, 9);
        assert_eq!(cmp.reasoning_paired.b_only, 0);
        assert!((cmp.reasoning_paired.diff - 0.9).abs() < 1e-12);
        assert!(cmp.reasoning_paired.mcnemar_p_two_sided < 0.005);
        assert!((cmp.passage_nll_paired.mean_diff - (-0.25)).abs() < 1e-12);
        assert!((cmp.decode_speed_ratio - 2.0).abs() < 1e-12);
        assert!((cmp.ttft_speed_ratio - 1.0).abs() < 1e-12);
    }
}
