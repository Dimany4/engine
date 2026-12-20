// Copyright (C) 2026, Hanzo AI, Inc. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::learning::{
    run_compile_job, CompileFactInput, CHECKSUMS_FILE, COMPILER_RECEIPT_FILE,
    DELTA_SAFETENSORS_FILE, PROJECT_HMEM_FILE,
};

fn test_identity() -> hanzo_engine::LearningModelIdentity {
    hanzo_engine::LearningModelIdentity {
        model_id: "zen7".into(),
        loaded_models: vec!["zen7".into()],
        base_model_sha256: Some("a".repeat(64)),
        tokenizer_sha256: Some("b".repeat(64)),
        ple_supported: true,
        ple_head_width: 256,
        ple_hash_fingerprint: Some("deadbeef01234567".into()),
        engine_version: "1.7.110".into(),
        git_rev: Some("issue310test".into()),
        ..Default::default()
    }
}

/// Build a well-conditioned 8x8 AlphaEdit fixture where protected controls span basis vectors
/// e0..e2 and the edit key lives in the orthogonal complement e4..e5.
fn alpha_edit_fit_fixture() -> Tier2FitInput {
    let d_out = 8usize;
    let d_in = 8usize;
    let mut w = vec![0.0f64; d_out * d_in];
    for i in 0..d_out {
        w[i * d_in + i] = 0.25;
    }
    // Two edit keys in orthogonal complement of protected dims 0..2
    let n_edits = 2usize;
    let mut keys = vec![0.0f64; d_in * n_edits];
    keys[4 * n_edits] = 1.0;
    keys[5 * n_edits + 1] = 1.0;
    // Desired outputs far from W*K
    let mut values = vec![0.0f64; d_out * n_edits];
    values[0 * n_edits] = 2.0;
    values[2 * n_edits] = -1.5;
    values[1 * n_edits + 1] = 1.75;
    values[6 * n_edits + 1] = 1.25;
    // Protected covariance C = e0 e0^T + e1 e1^T
    let mut cov = vec![0.0f64; d_in * d_in];
    cov[0 * d_in + 0] = 1.0;
    cov[1 * d_in + 1] = 1.0;

    Tier2FitInput {
        target_module: "model.layers.20.mlp.down_proj".into(),
        d_out,
        d_in,
        base_weight: w,
        keys,
        values,
        protected_covariance: Some(cov),
        rank: Some(2),
        lambda: Some(1.0),
        mu: Some(1e-4),
        null_threshold: Some(1e-4),
        solver: Some("alpha_edit".into()),
    }
}

#[tokio::test]
async fn negative_fixture_tier2_rejects_missing_material_and_no_op_fit() {
    let dir = tempfile::tempdir().unwrap();
    let out_missing = dir.path().join("t2_missing");
    std::fs::create_dir_all(&out_missing).unwrap();

    // 1. Negative fixture reproducing the old no-fit Tier 2 path (tier2_fit = None).
    let req_missing = CompileProjectRequest {
        project_id: "proj-310".into(),
        org_id: Some("acme".into()),
        scope: "project".into(),
        revision: "rev-0001-t2missing".into(),
        tier: CompilerTier::Tier2Fitted,
        facts: vec![CompileFactInput {
            id: "f1".into(),
            text: "Canary port is 9888".into(),
            ..Default::default()
        }],
        out_dir: out_missing.display().to_string(),
        ..Default::default()
    };
    let err = run_compile_job(
        "job-t2-missing".into(),
        req_missing,
        out_missing.clone(),
        test_identity(),
    )
    .await
    .expect_err("Tier2Fitted without real model material must fail closed");
    assert!(err.contains("requires real model material"), "err={err}");
    assert!(!out_missing.join(DELTA_SAFETENSORS_FILE).exists());

    // 2. Negative fixture: W * K == V (zero residual -> solver does no work) must fail closed.
    let out_noop = dir.path().join("t2_noop");
    std::fs::create_dir_all(&out_noop).unwrap();
    let mut noop_fit = alpha_edit_fit_fixture();
    // Set values = W * keys (0.25 * keys)
    noop_fit.values = noop_fit.keys.iter().map(|&x| 0.25 * x).collect();
    let req_noop = CompileProjectRequest {
        project_id: "proj-310".into(),
        org_id: Some("acme".into()),
        scope: "project".into(),
        revision: "rev-0002-t2noop".into(),
        tier: CompilerTier::Tier2Fitted,
        facts: vec![CompileFactInput {
            id: "f1".into(),
            text: "Canary port is 9888".into(),
            ..Default::default()
        }],
        out_dir: out_noop.display().to_string(),
        tier2_fit: Some(noop_fit),
        ..Default::default()
    };
    let err_noop = run_compile_job(
        "job-t2-noop".into(),
        req_noop,
        out_noop.clone(),
        test_identity(),
    )
    .await
    .expect_err("Tier2Fitted with zero effective delta must fail closed");
    assert!(err_noop.contains("zero effective delta") || err_noop.contains("did not reduce"));
}

#[tokio::test]
async fn tier2_alpha_edit_real_constrained_fit_emits_verified_delta_and_preserves_controls() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("t2_real");
    std::fs::create_dir_all(&out).unwrap();

    let req = CompileProjectRequest {
        project_id: "proj-310".into(),
        org_id: Some("acme".into()),
        scope: "project".into(),
        revision: "rev-0003-t2fit".into(),
        tier: CompilerTier::Tier2Fitted,
        facts: vec![CompileFactInput {
            id: "f1".into(),
            text: "Cluster omega listens on port 9888".into(),
            ..Default::default()
        }],
        controls: vec![CompileControlInput {
            id: "ctrl-math".into(),
            prompt: "What is the capital of France?".into(),
            expected_contains: vec!["Paris".into()],
        }],
        out_dir: out.display().to_string(),
        tier2_fit: Some(alpha_edit_fit_fixture()),
        ..Default::default()
    };

    let receipt = run_compile_job("job-t2-real".into(), req, out.clone(), test_identity())
        .await
        .expect("real AlphaEdit Tier 2 fit must succeed");
    assert_eq!(receipt.tier_used, CompilerTier::Tier2Fitted);
    assert_eq!(receipt.indexed_symbol_count, 1);
    assert!(receipt.changed_memory_rows > 0);
    assert!(receipt.fitted_value_proj_delta);
    assert_eq!(receipt.actual_optimization_steps, 0);
    assert_eq!(receipt.inference_recurrence_passes, 1);
    let pre = receipt.fitted_pre_residual.unwrap();
    let post = receipt.fitted_residual.unwrap();
    let drift = receipt.fitted_control_drift.unwrap();
    assert!(
        post < pre * 0.05,
        "expected sharp residual drop: pre={pre}, post={post}"
    );
    assert!(
        drift < 1e-6,
        "AlphaEdit must preserve protected covariance subspace: drift={drift}"
    );
    assert_eq!(receipt.fitted_rank, Some(2));
    assert!(receipt.delta_path.is_some());
    assert!(receipt
        .delta_sha256
        .as_deref()
        .is_some_and(|s| s.len() == 64));
    assert!(receipt.delta_bytes > 0);
    assert_eq!(receipt.changed_tensors.len(), 4);

    let loaded = MemoryBank::load_hmem(&out.join(PROJECT_HMEM_FILE)).unwrap();
    assert!(loaded.value_proj_delta.is_some());
    assert!(!loaded.rows.is_empty());
    assert!(out.join(DELTA_SAFETENSORS_FILE).is_file());
    assert!(out.join(COMPILER_RECEIPT_FILE).is_file());
    let checksums = std::fs::read_to_string(out.join(CHECKSUMS_FILE)).unwrap();
    assert!(checksums.contains(DELTA_SAFETENSORS_FILE));
    assert!(checksums.contains(PROJECT_HMEM_FILE));
}

#[tokio::test]
async fn auto_policy_stops_at_lowest_sufficient_tier_0_1_2_and_blocks_unverified_tier2() {
    let dir = tempfile::tempdir().unwrap();

    // A. Tier 0 sufficient: selection probe satisfied by symbol_index + disjoint control clean.
    let out_t0 = dir.path().join("auto_t0");
    std::fs::create_dir_all(&out_t0).unwrap();
    let req_t0 = CompileProjectRequest {
        project_id: "proj-310".into(),
        org_id: Some("acme".into()),
        scope: "project".into(),
        revision: "rev-0001-t0".into(),
        tier: CompilerTier::Auto,
        facts: vec![CompileFactInput {
            id: "f1".into(),
            text: "Cluster omega listens on port 9888".into(),
            ..Default::default()
        }],
        selection_probes: vec![CompileProbeInput {
            id: "p1".into(),
            prompt: "Which port does cluster omega listen on?".into(),
            expected_contains: vec!["9888".into()],
            require_parametric: false,
            require_weight_fit: false,
        }],
        controls: vec![CompileControlInput {
            id: "c1".into(),
            prompt: "Explain photosynthesis in plants".into(),
            expected_contains: vec!["chlorophyll".into()],
        }],
        out_dir: out_t0.display().to_string(),
        ..Default::default()
    };
    let r0 = run_compile_job(
        "job-auto-t0".into(),
        req_t0,
        out_t0.clone(),
        test_identity(),
    )
    .await
    .unwrap();
    assert_eq!(r0.tier_used, CompilerTier::Tier0Evidence);
    assert_eq!(r0.indexed_symbol_count, 1);
    assert_eq!(
        r0.changed_memory_rows, 0,
        "Tier 0 must write zero sparse memory rows"
    );
    assert!(r0.delta_path.is_none());
    assert_eq!(r0.actual_optimization_steps, 0);
    assert_eq!(r0.inference_recurrence_passes, 1);
    let dec0 = r0.tier_decision.as_ref().unwrap();
    assert_eq!(
        dec0.selected_tier,
        Some(MemoryCompilationTier::Tier0EvidenceRetrieval)
    );
    assert!(dec0.decoupled_from_inference_recurrence);

    // B. Tier 1 sufficient: selection probe requires direct parametric memory rows.
    let out_t1 = dir.path().join("auto_t1");
    std::fs::create_dir_all(&out_t1).unwrap();
    let req_t1 = CompileProjectRequest {
        project_id: "proj-310".into(),
        org_id: Some("acme".into()),
        scope: "project".into(),
        revision: "rev-0002-t1".into(),
        tier: CompilerTier::Auto,
        facts: vec![CompileFactInput {
            id: "f1".into(),
            text: "Cluster omega listens on port 9888".into(),
            ..Default::default()
        }],
        selection_probes: vec![CompileProbeInput {
            id: "p1".into(),
            prompt: "cluster omega listens on port 9888".into(),
            expected_contains: vec!["9888".into()],
            require_parametric: true,
            require_weight_fit: false,
        }],
        out_dir: out_t1.display().to_string(),
        ..Default::default()
    };
    let r1 = run_compile_job(
        "job-auto-t1".into(),
        req_t1,
        out_t1.clone(),
        test_identity(),
    )
    .await
    .unwrap();
    assert_eq!(r1.tier_used, CompilerTier::Tier1Hmem);
    assert!(
        r1.changed_memory_rows > 0,
        "Tier 1 must write actual sparse memory rows"
    );
    assert!(r1.changed_memory_row_bytes > 0);
    assert!(r1.delta_path.is_none());
    let dec1 = r1.tier_decision.as_ref().unwrap();
    assert_eq!(
        dec1.selected_tier,
        Some(MemoryCompilationTier::Tier1DirectMemoryUpdate)
    );

    // C. Tier 2 in Auto WITHOUT mandatory nonlinear eval MUST fail closed (BlockedByPolicy).
    let out_t2_block = dir.path().join("auto_t2_block");
    std::fs::create_dir_all(&out_t2_block).unwrap();
    let req_t2_block = CompileProjectRequest {
        project_id: "proj-310".into(),
        org_id: Some("acme".into()),
        scope: "project".into(),
        revision: "rev-0003-t2block".into(),
        tier: CompilerTier::Auto,
        facts: vec![CompileFactInput {
            id: "f1".into(),
            text: "Cluster omega listens on port 9888".into(),
            ..Default::default()
        }],
        selection_probes: vec![CompileProbeInput {
            id: "p1".into(),
            prompt: "What port does omega use?".into(),
            expected_contains: vec!["9888".into()],
            require_parametric: true,
            require_weight_fit: true,
        }],
        out_dir: out_t2_block.display().to_string(),
        tier2_fit: Some(alpha_edit_fit_fixture()),
        tier2_nonlinear_eval: None,
        ..Default::default()
    };
    let err_block = run_compile_job(
        "job-auto-t2-block".into(),
        req_t2_block,
        out_t2_block,
        test_identity(),
    )
    .await
    .expect_err("Tier 2 without nonlinear generated-answer probe must be blocked by policy");
    assert!(err_block.contains("BlockedByPolicy"));

    // D. Auto with empty selection_probes MUST fail closed (never fabricate 100% Tier 1 recall).
    let out_empty_probes = dir.path().join("auto_empty_probes");
    std::fs::create_dir_all(&out_empty_probes).unwrap();
    let req_empty_probes = CompileProjectRequest {
        project_id: "proj-310".into(),
        org_id: Some("acme".into()),
        scope: "project".into(),
        revision: "rev-0004-empty-probes".into(),
        tier: CompilerTier::Auto,
        facts: vec![CompileFactInput {
            id: "f1".into(),
            text: "Cluster omega listens on port 9888".into(),
            ..Default::default()
        }],
        selection_probes: Vec::new(),
        out_dir: out_empty_probes.display().to_string(),
        ..Default::default()
    };
    let err_empty = run_compile_job(
        "job-auto-empty-probes".into(),
        req_empty_probes,
        out_empty_probes,
        test_identity(),
    )
    .await
    .expect_err("Auto without selection_probes must fail closed");
    assert!(err_empty.contains("invalid_measurement"), "err={err_empty}");

    // E. Caller-supplied tier2_nonlinear_eval MUST be rejected fail-closed (never trusted as
    //    qualification authority).
    let out_t2_forged = dir.path().join("auto_t2_forged");
    std::fs::create_dir_all(&out_t2_forged).unwrap();
    let req_t2_forged = CompileProjectRequest {
        project_id: "proj-310".into(),
        org_id: Some("acme".into()),
        scope: "project".into(),
        revision: "rev-0005-t2forged".into(),
        tier: CompilerTier::Auto,
        facts: vec![CompileFactInput {
            id: "f1".into(),
            text: "Cluster omega listens on port 9888".into(),
            ..Default::default()
        }],
        selection_probes: vec![CompileProbeInput {
            id: "p1".into(),
            prompt: "What port does omega use?".into(),
            expected_contains: vec!["9888".into()],
            require_parametric: true,
            require_weight_fit: true,
        }],
        out_dir: out_t2_forged.display().to_string(),
        tier2_fit: Some(alpha_edit_fit_fixture()),
        tier2_nonlinear_eval: Some(TierProbeOutcome {
            generated_answer_recall: 0.98,
            control_retention: 0.99,
            structural_ok: true,
            isolation_ok: true,
            rollback_ok: true,
        }),
        ..Default::default()
    };
    let err_forged = run_compile_job(
        "job-auto-t2-forged".into(),
        req_t2_forged,
        out_t2_forged,
        test_identity(),
    )
    .await
    .expect_err("caller-supplied tier2_nonlinear_eval must be rejected fail-closed");
    assert!(
        err_forged.contains("invalid_measurement") && err_forged.contains("tier2_nonlinear_eval"),
        "err={err_forged}"
    );

    // F. Auto reaching Tier 3 MUST NOT fabricate passing Tier 3 recall/retention/isolation/rollback.
    let out_t3_synth = dir.path().join("auto_t3_no_synth");
    std::fs::create_dir_all(&out_t3_synth).unwrap();
    let req_t3_synth = CompileProjectRequest {
        project_id: "proj-310".into(),
        org_id: Some("acme".into()),
        scope: "project".into(),
        revision: "rev-0006-t3-nosynth".into(),
        tier: CompilerTier::Auto,
        max_tier: Some(CompilerTier::Tier3Autograd),
        facts: vec![CompileFactInput {
            id: "f1".into(),
            text: "Cluster omega listens on port 9888".into(),
            ..Default::default()
        }],
        selection_probes: vec![CompileProbeInput {
            id: "p1".into(),
            prompt: "Completely unrelated semantic inference query?".into(),
            expected_contains: vec!["unmatched-answer".into()],
            require_parametric: true,
            require_weight_fit: true,
        }],
        out_dir: out_t3_synth.display().to_string(),
        tier2_fit: None,
        ..Default::default()
    };
    let err_t3 = run_compile_job(
        "job-auto-t3-nosynth".into(),
        req_t3_synth,
        out_t3_synth,
        test_identity(),
    )
    .await
    .expect_err("Auto must never fabricate a passing Tier 3 outcome without real evaluation");
    assert!(
        err_t3.contains("tier escalation policy rejected compilation"),
        "err={err_t3}"
    );
}

#[test]
fn tier3_corpus_enforces_non_empty_disjoint_heldout_and_controls() {
    let req = CompileProjectRequest {
        project_id: "proj-310".into(),
        revision: "rev-t3".into(),
        facts: vec![CompileFactInput {
            id: "f1".into(),
            text: "Cluster omega listens on port 9888".into(),
            ..Default::default()
        }],
        controls: vec![CompileControlInput {
            id: "ctrl-1".into(),
            prompt: "What is the boiling point of water at sea level?".into(),
            expected_contains: vec!["100".into()],
        }],
        ..Default::default()
    };
    let corpus = build_tier3_corpus_json("proj-310", Some(&"e".repeat(64)), &req).unwrap();
    let fact0 = &corpus["facts"][0];
    assert!(!fact0["heldout_en"].as_array().unwrap().is_empty());
    assert!(!fact0["heldout_multilingual"].as_array().unwrap().is_empty());
    assert_eq!(corpus["controls"].as_array().unwrap().len(), 1);

    // Overlapping control MUST be rejected.
    let bad_ctrl = CompileProjectRequest {
        controls: vec![CompileControlInput {
            id: "ctrl-dup".into(),
            prompt: "  cluster omega listens on   PORT 9888 ".into(),
            expected_contains: vec!["9888".into()],
        }],
        ..req.clone()
    };
    assert!(build_tier3_corpus_json("proj-310", None, &bad_ctrl).is_err());

    // Held-out duplicating train_prompt MUST be rejected.
    let bad_heldout = CompileProjectRequest {
        facts: vec![CompileFactInput {
            id: "f1".into(),
            text: "Cluster omega listens on port 9888".into(),
            train_prompts: vec!["Which port does omega use?".into()],
            heldout_en: vec!["which port does omega use?".into()],
            ..Default::default()
        }],
        ..req
    };
    assert!(build_tier3_corpus_json("proj-310", None, &bad_heldout).is_err());
}

#[tokio::test]
async fn tier2_rejects_forbidden_placeholder_target_module() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("t2_placeholder");
    std::fs::create_dir_all(&out).unwrap();
    let mut bad_fit = alpha_edit_fit_fixture();
    bad_fit.target_module = "engram.project_memory".into();
    let req = CompileProjectRequest {
        project_id: "proj-310".into(),
        org_id: Some("acme".into()),
        scope: "project".into(),
        revision: "rev-placeholder".into(),
        tier: CompilerTier::Tier2Fitted,
        facts: vec![CompileFactInput {
            id: "f1".into(),
            text: "Cluster omega listens on port 9888".into(),
            ..Default::default()
        }],
        out_dir: out.display().to_string(),
        tier2_fit: Some(bad_fit),
        ..Default::default()
    };
    let err = run_compile_job("job-t2-ph".into(), req, out.clone(), test_identity())
        .await
        .expect_err("forbidden placeholder target_module must fail closed");
    assert!(err.contains("forbidden placeholder target_module"));
    assert!(!out.join(crate::learning::DELTA_SAFETENSORS_FILE).exists());
}
