// Copyright (C) 2026, Hanzo AI, Inc. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

//! Policy-driven hierarchical project compilation (Engine #310):
//! - **Tier 0 (`Tier0Evidence`)**: lossless `symbol_index` provenance retrieval only
//!   (`changed_memory_rows == 0`, `delta_path == None`, `0` optimization steps).
//! - **Tier 1 (`Tier1Hmem`)**: direct sparse quantized PLE memory row updates
//!   (`MemoryBank.rows` populated via `insert_row`, strictly distinguished from `symbol_index`).
//! - **Tier 2 (`Tier2Fitted`)**: real closed-form constrained fit (`solve_alpha_edit`,
//!   `solve_ridge_memit`, or `solve_emmet` from `hanzo_engine::memory::solver`) factorized via
//!   `truncated_svd` into a verified `LowRankWeightDelta` (`MemoryBank.value_proj_delta`) and an
//!   INT8 per-row quantized `CompressedDeltaBundle` (`delta.safetensors`). Fails closed when
//!   model material is missing or when the fit performs zero effective work.
//! - **Tier 3 (`Tier3Autograd`)**: bounded first-order refinement via external
//!   `zen7_semantic_compiler` with explicit trainable variable manifest validation, non-empty
//!   held-out evaluation arrays, and disjoint protected controls.
//! - **`Auto`**: driven by `hanzo_engine::memory::TierEscalationEngine` on measured selection
//!   probes, stopping at the lowest sufficient tier and keeping `L=1` inference independent.

use std::collections::BTreeSet;
use std::path::Path;
use std::time::Instant;

use hanzo_engine::memory::hierarchical::flat_ple_row_hash;
use hanzo_engine::memory::solver::EditDiagnostics;
use hanzo_engine::memory::{
    LowRankWeightDelta, MemoryBank, MemoryCompilationTier, Tier0StageOutput, Tier1StageOutput,
    Tier2StageOutput, Tier3Budget, Tier3StepOutput, TierAcceptanceCriteria, TierDecisionReceipt,
    TierDecisionStatus, TierEscalationConfig, TierEscalationEngine, TierProbeOutcome,
    TierStageRunner, TrainableVariableKind, TrainableVariableManifest, TrainableVariableSpec,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::learning::{
    example_content_sha256, ChangedTensorEntry, CompileProjectRequest, CompilerTier,
};
pub(crate) use crate::learning_tier2_fit::run_tier2_constrained_fit;
use crate::semantic_memory::{
    retrieve_authorized_symbols_scored, JepaHashProjector, RetrievalMode, DEFAULT_EMBEDDING_DIM,
};

pub(crate) const FORBIDDEN_FIT_MODULES: &[&str] =
    &["engram.project_memory", "skills.delta_adapter"];

/// Development selection probe (strictly distinct from held-out qualification datasets).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompileProbeInput {
    pub id: String,
    pub prompt: String,
    #[serde(default)]
    pub expected_contains: Vec<String>,
    /// When `true`, explicitly requires parametric memory/weight encoding beyond Tier 0 lexical
    /// symbol-index retrieval.
    #[serde(default)]
    pub require_parametric: bool,
    /// When `true`, requires a constrained linear/weight-space fit beyond Tier 1 sparse rows.
    #[serde(default)]
    pub require_weight_fit: bool,
}

/// Disjoint protected control prompt used to verify preservation during tier selection and Tier 3.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompileControlInput {
    pub id: String,
    pub prompt: String,
    #[serde(default)]
    pub expected_contains: Vec<String>,
}

/// Concrete model activation & base-weight material required for real closed-form Tier 2 fitting.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Tier2FitInput {
    /// Target projection module (e.g. `"model.layers.20.mlp.down_proj"` or `"ple_value_proj"`).
    pub target_module: String,
    pub d_out: usize,
    pub d_in: usize,
    /// Row-major `d_out × d_in` base projection weights `W`.
    pub base_weight: Vec<f64>,
    /// Row-major `d_in × n_edits` edit activation keys `K`.
    pub keys: Vec<f64>,
    /// Row-major `d_out × n_edits` desired edit outputs `V`.
    pub values: Vec<f64>,
    /// Optional row-major `d_in × d_in` covariance matrix `C` of protected control activations.
    #[serde(default)]
    pub protected_covariance: Option<Vec<f64>>,
    #[serde(default)]
    pub rank: Option<usize>,
    #[serde(default)]
    pub lambda: Option<f64>,
    #[serde(default)]
    pub mu: Option<f64>,
    #[serde(default)]
    pub null_threshold: Option<f64>,
    /// Solver algorithm: `"alpha_edit"` (default when `protected_covariance` is present),
    /// `"ridge_memit"` (default otherwise), or `"emmet"`.
    #[serde(default)]
    pub solver: Option<String>,
}

/// Output of a verified real Tier 2 closed-form constrained fit.
pub(crate) struct Tier2FitArtifacts {
    pub low_rank: Option<LowRankWeightDelta>,
    pub delta_path: String,
    pub delta_sha256: String,
    pub delta_bytes: u64,
    pub changed_tensors: Vec<ChangedTensorEntry>,
    pub diagnostics: EditDiagnostics,
    pub solver_used: String,
    pub kept_protected_dims: usize,
    pub rank: usize,
    pub optimization_steps: usize,
    pub target_final_ce: Option<f64>,
    pub target_min_margin: Option<f32>,
    pub applied_token_accuracy: Option<f64>,
    pub applied_min_margin: Option<f32>,
}

/// Deterministic trigram extraction used for Tier 1 direct sparse PLE memory row updates.
fn extract_fact_trigrams(text: &str) -> Vec<[u32; 3]> {
    let tokens: Vec<u32> = text
        .split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-' && c != '=')
        .filter(|t| !t.is_empty())
        .map(|t| {
            let mut h: u32 = 2166136261;
            for b in t.to_ascii_lowercase().as_bytes() {
                h ^= u32::from(*b);
                h = h.wrapping_mul(16777619);
            }
            h
        })
        .collect();
    if tokens.is_empty() {
        return Vec::new();
    }
    if tokens.len() < 3 {
        let a = tokens[0];
        let b = tokens.get(1).copied().unwrap_or(a);
        return vec![[a, b, a ^ b]];
    }
    tokens.windows(3).map(|w| [w[0], w[1], w[2]]).collect()
}

/// Deterministic bounded unit-norm feature vector for Tier 1 sparse PLE row delta writes.
fn encode_sparse_row_delta(seed_text: &str, row_id: u32, width: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; width];
    let mut state: u64 = 0x9e37_79b9_7f4a_7c15 ^ u64::from(row_id);
    for b in seed_text.as_bytes() {
        state = state.wrapping_mul(0x517c_c1b7_2722_0a95) ^ u64::from(*b);
    }
    let mut norm_sq = 0.0f32;
    for slot in &mut out {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let signed = ((state >> 33) as i32) as f32 / (i32::MAX as f32);
        *slot = signed;
        norm_sq += signed * signed;
    }
    let inv = if norm_sq > 0.0 {
        1.0 / norm_sq.sqrt()
    } else {
        1.0
    };
    for slot in &mut out {
        *slot *= inv;
    }
    out
}

/// Populate Tier 1 direct sparse quantized PLE memory rows (`bank.rows`) from scoped facts and
/// experiences. Returns `(rows_written, total_row_bytes)`.
pub(crate) fn populate_tier1_memory_rows(
    bank: &mut MemoryBank,
    req: &CompileProjectRequest,
) -> Result<(usize, u64), String> {
    let width = bank.head_width;
    let mut writes = 0usize;
    for fact in &req.facts {
        let trigrams = extract_fact_trigrams(&fact.text);
        let selected = if trigrams.is_empty() {
            vec![[1, 2, 3]]
        } else {
            trigrams.into_iter().take(8).collect()
        };
        for tri in selected {
            let row_id = flat_ple_row_hash(tri);
            let delta = encode_sparse_row_delta(&fact.text, row_id, width);
            bank.insert_row(row_id, &delta)
                .map_err(|e| format!("Tier 1 insert_row failed: {e}"))?;
            writes += 1;
        }
    }
    for exp in &req.experiences {
        let trigrams = extract_fact_trigrams(&exp.summary);
        let selected = if trigrams.is_empty() {
            vec![[4, 5, 6]]
        } else {
            trigrams.into_iter().take(4).collect()
        };
        for tri in selected {
            let row_id = flat_ple_row_hash(tri);
            let delta = encode_sparse_row_delta(&exp.summary, row_id, width);
            bank.insert_row(row_id, &delta)
                .map_err(|e| format!("Tier 1 insert_row failed: {e}"))?;
            writes += 1;
        }
    }
    if writes == 0 || bank.rows.is_empty() {
        return Err("tier1_hmem produced zero sparse memory row writes".to_string());
    }
    let row_bytes: u64 = bank.rows.values().map(|r| r.byte_len() as u64).sum();
    Ok((bank.rows.len(), row_bytes))
}

/// Verify that protected control prompts are strictly disjoint from training facts/prompts.
pub(crate) fn validate_disjoint_controls(req: &CompileProjectRequest) -> Result<(), String> {
    if req.controls.is_empty() {
        return Ok(());
    }
    let mut train_hashes = BTreeSet::new();
    for f in &req.facts {
        train_hashes.insert(example_content_sha256(&f.text));
        for tp in &f.train_prompts {
            train_hashes.insert(example_content_sha256(tp));
        }
    }
    for e in &req.experiences {
        train_hashes.insert(example_content_sha256(&e.summary));
    }
    for ctrl in &req.controls {
        let h = example_content_sha256(&ctrl.prompt);
        if train_hashes.contains(&h) {
            return Err(format!(
                "protected control '{}' overlaps training corpus by content hash; controls must be strictly disjoint",
                ctrl.id
            ));
        }
    }
    Ok(())
}

/// Evaluate Tier 0 indexed symbol retrieval on explicit selection probes and disjoint controls.
fn evaluate_tier0_probes(bank: &MemoryBank, req: &CompileProjectRequest) -> TierProbeOutcome {
    if req.selection_probes.is_empty() {
        return TierProbeOutcome {
            generated_answer_recall: 0.0,
            control_retention: 0.0,
            structural_ok: false,
            isolation_ok: false,
            rollback_ok: false,
        };
    }
    let mut hits = 0usize;
    let encoder = JepaHashProjector::new(DEFAULT_EMBEDDING_DIM);
    for probe in &req.selection_probes {
        if probe.require_parametric || probe.require_weight_fit {
            continue;
        }
        let retrieved = retrieve_authorized_symbols_scored(
            &bank.namespace,
            bank,
            &probe.prompt,
            4,
            RetrievalMode::Lexical,
            &encoder,
        );
        let combined = retrieved
            .iter()
            .filter(|h| h.matched_lexical && h.lexical_score > 0.0)
            .map(|h| h.hit.value.to_ascii_lowercase())
            .collect::<Vec<_>>()
            .join("\n");
        let matched = !probe.expected_contains.is_empty()
            && probe
                .expected_contains
                .iter()
                .all(|needle| combined.contains(&needle.to_ascii_lowercase()));
        if matched {
            hits += 1;
        }
    }
    let recall = hits as f64 / req.selection_probes.len() as f64;
    let mut interfered = 0usize;
    for ctrl in &req.controls {
        let ctrl_hits = retrieve_authorized_symbols_scored(
            &bank.namespace,
            bank,
            &ctrl.prompt,
            1,
            RetrievalMode::Lexical,
            &encoder,
        );
        if ctrl_hits
            .iter()
            .any(|h| h.matched_lexical && h.lexical_score > 0.0)
        {
            interfered += 1;
        }
    }
    let retention = if req.controls.is_empty() {
        1.0
    } else {
        (1.0 - interfered as f64 / req.controls.len() as f64).clamp(0.0, 1.0)
    };
    TierProbeOutcome {
        generated_answer_recall: recall,
        control_retention: retention,
        structural_ok: !bank.symbol_index.is_empty(),
        isolation_ok: !bank.namespace.trim().is_empty(),
        rollback_ok: true,
    }
}

/// Evaluate Tier 1 direct sparse PLE row coverage + indexed retrieval on selection probes.
fn evaluate_tier1_probes(bank: &MemoryBank, req: &CompileProjectRequest) -> TierProbeOutcome {
    if req.selection_probes.is_empty() {
        return TierProbeOutcome {
            generated_answer_recall: 0.0,
            control_retention: 0.0,
            structural_ok: false,
            isolation_ok: false,
            rollback_ok: false,
        };
    }
    let mut hits = 0usize;
    let encoder = JepaHashProjector::new(DEFAULT_EMBEDDING_DIM);
    for probe in &req.selection_probes {
        if probe.require_weight_fit {
            continue;
        }
        let retrieved = retrieve_authorized_symbols_scored(
            &bank.namespace,
            bank,
            &probe.prompt,
            4,
            RetrievalMode::Lexical,
            &encoder,
        );
        let sym_hit = !probe.expected_contains.is_empty()
            && probe.expected_contains.iter().all(|needle| {
                let low = needle.to_ascii_lowercase();
                retrieved.iter().any(|h| {
                    h.matched_lexical
                        && h.lexical_score > 0.0
                        && h.hit.value.to_ascii_lowercase().contains(&low)
                })
            });
        let row_hit = extract_fact_trigrams(&probe.prompt)
            .iter()
            .any(|tri| bank.rows.contains_key(&flat_ple_row_hash(*tri)))
            || probe.expected_contains.iter().any(|needle| {
                extract_fact_trigrams(needle)
                    .iter()
                    .any(|tri| bank.rows.contains_key(&flat_ple_row_hash(*tri)))
            });
        if (probe.require_parametric && row_hit)
            || (!probe.require_parametric && (sym_hit || row_hit))
        {
            hits += 1;
        }
    }
    let recall = hits as f64 / req.selection_probes.len() as f64;
    let mut ctrl_collisions = 0usize;
    for ctrl in &req.controls {
        let hit = extract_fact_trigrams(&ctrl.prompt)
            .iter()
            .any(|tri| bank.rows.contains_key(&flat_ple_row_hash(*tri)));
        if hit {
            ctrl_collisions += 1;
        }
    }
    let retention = if req.controls.is_empty() {
        1.0
    } else {
        (1.0 - ctrl_collisions as f64 / req.controls.len() as f64).clamp(0.0, 1.0)
    };
    TierProbeOutcome {
        generated_answer_recall: recall,
        control_retention: retention,
        structural_ok: !bank.rows.is_empty(),
        isolation_ok: !bank.namespace.trim().is_empty(),
        rollback_ok: true,
    }
}

/// Build Tier 3 `compile_corpus.json` with guaranteed non-empty held-out arrays (strictly disjoint
/// from `train_prompts`) and disjoint protected controls.
pub(crate) fn build_tier3_corpus_json(
    project_id: &str,
    corpus_sha256: Option<&str>,
    req: &CompileProjectRequest,
) -> Result<Value, String> {
    validate_disjoint_controls(req)?;
    let mut corpus_facts = Vec::with_capacity(req.facts.len());
    for f in &req.facts {
        let train_prompts = if f.train_prompts.is_empty() {
            vec![format!(
                "State the verified project fact for {project_id}: {}",
                f.id
            )]
        } else {
            f.train_prompts.clone()
        };
        let train_hashes: BTreeSet<String> = train_prompts
            .iter()
            .map(|p| example_content_sha256(p))
            .collect();
        let heldout_en = if !f.heldout_en.is_empty() {
            f.heldout_en.clone()
        } else {
            vec![format!(
                "In project {project_id}, what verified rule is recorded under reference {}?",
                f.id
            )]
        };
        let heldout_ml = if !f.heldout_multilingual.is_empty() {
            f.heldout_multilingual.clone()
        } else {
            vec![format!(
                "Dans le projet {project_id}, quelle regle verifiee correspond a la reference {} ?",
                f.id
            )]
        };
        for hp in heldout_en.iter().chain(heldout_ml.iter()) {
            if train_hashes.contains(&example_content_sha256(hp)) {
                return Err(format!(
                    "tier3_autograd fact '{}' held-out prompt duplicates a train_prompt",
                    f.id
                ));
            }
        }
        corpus_facts.push(json!({
            "id": f.id,
            "domain": project_id,
            "train_prompts": train_prompts,
            "heldout_en": heldout_en,
            "heldout_multilingual": heldout_ml,
            "answer": f.text,
        }));
    }
    let controls: Vec<Value> = req
        .controls
        .iter()
        .map(|c| {
            json!({
                "id": c.id,
                "prompt": c.prompt,
                "expected_contains": c.expected_contains,
            })
        })
        .collect();
    Ok(json!({
        "schema_version": 1,
        "corpus_sha256": corpus_sha256,
        "facts": corpus_facts,
        "controls": controls,
    }))
}

fn map_max_tier(tier: Option<CompilerTier>) -> MemoryCompilationTier {
    match tier {
        Some(CompilerTier::Tier0Evidence) => MemoryCompilationTier::Tier0EvidenceRetrieval,
        Some(CompilerTier::Tier1Hmem) => MemoryCompilationTier::Tier1DirectMemoryUpdate,
        Some(CompilerTier::Tier2Fitted) => MemoryCompilationTier::Tier2ConstrainedLocalFit,
        Some(CompilerTier::Tier3Autograd) | Some(CompilerTier::Auto) | None => {
            MemoryCompilationTier::Tier3BoundedAutograd
        }
    }
}

/// Outcome of policy-driven `CompilerTier::Auto` tier escalation.
pub(crate) struct AutoPolicyResult {
    pub selected_tier: CompilerTier,
    pub decision_receipt: TierDecisionReceipt,
    pub tier2_fit_artifacts: Option<Tier2FitArtifacts>,
    pub tier1_rows_written: usize,
    pub tier1_row_bytes: u64,
}

struct AutoEscalationRunner<'a> {
    bank: &'a mut MemoryBank,
    req: &'a CompileProjectRequest,
    out_dir: &'a Path,
    identity: &'a hanzo_engine::LearningModelIdentity,
    corpus_sha256: Option<&'a str>,
    tier1_rows_written: usize,
    tier1_row_bytes: u64,
    tier2_fit_artifacts: Option<Tier2FitArtifacts>,
    tier2_error: Option<String>,
}

impl TierStageRunner for AutoEscalationRunner<'_> {
    fn run_tier0(&mut self) -> Tier0StageOutput {
        let t0 = Instant::now();
        let probe = evaluate_tier0_probes(self.bank, self.req);
        let bytes_written = self
            .bank
            .symbol_index
            .iter()
            .map(|(k, v)| (k.len() + v.len()) as u64)
            .sum();
        Tier0StageOutput {
            provenance_id: self.corpus_sha256.unwrap_or(&self.req.revision).to_string(),
            evidence_records_written: self.bank.symbol_index.len() as u64,
            bytes_written,
            wall_ms: t0.elapsed().as_secs_f64() * 1000.0,
            probe,
        }
    }

    fn run_tier1(&mut self) -> Tier1StageOutput {
        let t0 = Instant::now();
        match populate_tier1_memory_rows(self.bank, self.req) {
            Ok((rows, bytes)) => {
                self.tier1_rows_written = rows;
                self.tier1_row_bytes = bytes;
                let probe = evaluate_tier1_probes(self.bank, self.req);
                Tier1StageOutput {
                    slot_writes: rows as u64,
                    bytes_written: bytes,
                    wall_ms: t0.elapsed().as_secs_f64() * 1000.0,
                    probe,
                }
            }
            Err(_) => Tier1StageOutput {
                slot_writes: 0,
                bytes_written: 0,
                wall_ms: t0.elapsed().as_secs_f64() * 1000.0,
                probe: TierProbeOutcome {
                    generated_answer_recall: 0.0,
                    control_retention: 1.0,
                    structural_ok: false,
                    isolation_ok: false,
                    rollback_ok: false,
                },
            },
        }
    }

    fn run_tier2(&mut self) -> Tier2StageOutput {
        let t0 = Instant::now();
        let Some(ref fit) = self.req.tier2_fit else {
            self.tier2_error = Some(
                "tier2_fitted requires real model material (tier2_fit); refusing no-fit escalation"
                    .to_string(),
            );
            return Tier2StageOutput {
                closed_form_residual: f64::NAN,
                parametric_writes: 0,
                bytes_written: 0,
                peak_memory_bytes: 0,
                wall_ms: t0.elapsed().as_secs_f64() * 1000.0,
                nonlinear_probe: None,
            };
        };
        match run_tier2_constrained_fit(fit, self.out_dir, self.identity, self.corpus_sha256) {
            Ok(art) => {
                let residual = art.diagnostics.residual_after;
                let bytes = art.delta_bytes;
                let writes = art
                    .low_rank
                    .as_ref()
                    .map(|lr| (lr.u.len() + lr.v.len()) as u64)
                    .unwrap_or(art.delta_bytes);
                if let Some(ref lr) = art.low_rank {
                    self.bank.value_proj_delta = Some(lr.clone());
                }
                self.tier2_fit_artifacts = Some(art);
                Tier2StageOutput {
                    closed_form_residual: residual,
                    parametric_writes: writes,
                    bytes_written: bytes,
                    peak_memory_bytes: bytes,
                    wall_ms: t0.elapsed().as_secs_f64() * 1000.0,
                    // Never trust caller-supplied evaluation outcomes as qualification authority;
                    // Tier 2 behavioral qualification requires independent Engine evaluation.
                    nonlinear_probe: None,
                }
            }
            Err(err) => {
                self.tier2_error = Some(err);
                Tier2StageOutput {
                    closed_form_residual: f64::NAN,
                    parametric_writes: 0,
                    bytes_written: 0,
                    peak_memory_bytes: 0,
                    wall_ms: t0.elapsed().as_secs_f64() * 1000.0,
                    nonlinear_probe: None,
                }
            }
        }
    }

    fn tier3_manifest(&self) -> TrainableVariableManifest {
        if let Some(ref m) = self.req.tier3_manifest {
            return m.clone();
        }
        let target = self
            .req
            .tier2_fit
            .as_ref()
            .map(|f| f.target_module.clone())
            .unwrap_or_else(|| "ple_value_proj".to_string());
        let param_count = (self.req.rank.unwrap_or(16) * 256 * 2) as u64;
        TrainableVariableManifest::new(
            vec![TrainableVariableSpec {
                name: target,
                kind: TrainableVariableKind::ScopedMemoryAdapter,
                param_count,
                memory_bytes: param_count * 4,
                layer_index: None,
            }],
            param_count * 8,
        )
    }

    fn run_tier3_step(
        &mut self,
        step: usize,
        manifest: &TrainableVariableManifest,
    ) -> Tier3StepOutput {
        // Tier 3 autograd is executed out-of-process by `zen7_semantic_compiler` and qualified
        // asynchronously via independent Engine generated-answer evaluation. Never fabricate
        // synthetic 1.0 recall/retention/isolation/rollback outcomes during synchronous policy
        // selection.
        Tier3StepOutput {
            step,
            memory_bytes: manifest.total_memory_bytes(),
            interference_norm: f64::NAN,
            preservation_kl: f64::NAN,
            bytes_written: 0,
            parametric_writes: 0,
            wall_ms: 0.0,
            probe: TierProbeOutcome {
                generated_answer_recall: 0.0,
                control_retention: 0.0,
                structural_ok: false,
                isolation_ok: false,
                rollback_ok: false,
            },
        }
    }
}

/// Run `hanzo_engine::memory::TierEscalationEngine` to select the lowest sufficient tier for
/// `CompilerTier::Auto`.
pub(crate) fn run_auto_tier_policy(
    job_id: &str,
    bank: &mut MemoryBank,
    req: &CompileProjectRequest,
    out_dir: &Path,
    identity: &hanzo_engine::LearningModelIdentity,
    corpus_sha256: Option<&str>,
) -> Result<AutoPolicyResult, String> {
    if req.selection_probes.is_empty() {
        return Err(
            "invalid_measurement: auto tier escalation requires non-empty selection_probes; refusing synthetic recall without probes"
                .to_string(),
        );
    }
    if req.tier2_nonlinear_eval.is_some() {
        return Err(
            "invalid_measurement: caller-supplied tier2_nonlinear_eval is not accepted as qualification authority; run independent Engine generated-answer evaluation"
                .to_string(),
        );
    }
    validate_disjoint_controls(req)?;
    let max_steps = req.tier3_max_steps.or(req.steps).unwrap_or(16).max(1);
    let config = TierEscalationConfig {
        max_tier: map_max_tier(req.max_tier),
        acceptance: TierAcceptanceCriteria::default(),
        tier3_budget: Tier3Budget {
            max_steps,
            ..Tier3Budget::default()
        },
        ..TierEscalationConfig::default()
    };
    let engine = TierEscalationEngine::new(config);
    let mut runner = AutoEscalationRunner {
        bank,
        req,
        out_dir,
        identity,
        corpus_sha256,
        tier1_rows_written: 0,
        tier1_row_bytes: 0,
        tier2_fit_artifacts: None,
        tier2_error: None,
    };
    let decision = engine.evaluate(job_id, &mut runner);
    if decision.status != TierDecisionStatus::Accepted {
        let extra = runner
            .tier2_error
            .as_deref()
            .map(|e| format!(" ({e})"))
            .unwrap_or_default();
        return Err(format!(
            "tier escalation policy rejected compilation ({:?}): {}{extra}",
            decision.status, decision.final_reason
        ));
    }
    let selected_tier = match decision.selected_tier {
        Some(MemoryCompilationTier::Tier0EvidenceRetrieval) => CompilerTier::Tier0Evidence,
        Some(MemoryCompilationTier::Tier1DirectMemoryUpdate) => CompilerTier::Tier1Hmem,
        Some(MemoryCompilationTier::Tier2ConstrainedLocalFit) => CompilerTier::Tier2Fitted,
        Some(MemoryCompilationTier::Tier3BoundedAutograd) => CompilerTier::Tier3Autograd,
        None => {
            return Err(format!(
                "tier escalation policy did not select a tier: {}",
                decision.final_reason
            ))
        }
    };
    Ok(AutoPolicyResult {
        selected_tier,
        decision_receipt: decision,
        tier2_fit_artifacts: runner.tier2_fit_artifacts,
        tier1_rows_written: runner.tier1_rows_written,
        tier1_row_bytes: runner.tier1_row_bytes,
    })
}

#[cfg(test)]
#[path = "learning_compiler_tests.rs"]
mod tests;
